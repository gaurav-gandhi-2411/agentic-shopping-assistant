"""POST /style/from-image — visual look-composition from an uploaded image.

Flow
----
1. Demo-guard checks (same as POST /chat).
2. Validate file size (hard 15 MB cap).
3. Open the bytes in-memory via PIL (HEIC via pillow-heif) with an explicit format
   list: the bytes decide, the declared content-type is ignored. Reject any other
   format and any image over the pixel cap before a pixel is decoded.
4. CLIP-encode the image → 512-d vector.
5. **Drop image bytes immediately** — they are never written to disk/DB/log.
6. FAISS nearest-neighbour search in the brand's CLIP-text index.
7. Pick the top valid article_id as anchor → call compose_outfit_variants.
8. Generate grounded rationales + build cart links.
9. Return the same shape as POST /chat outfit responses.

Privacy guarantee
-----------------
- ``upload_bytes`` is a local variable; it is explicitly deleted (``del``) and
  Python's reference counting ensures the buffer is freed before any I/O-bound
  work starts.
- ``pil_img`` is similarly cleared after ``encode_image`` returns.
- No image data appears in any log statement (structlog or stdlib).
- The ``max_request_body_size="never"`` Sentry option in main.py already
  prevents request bodies from reaching Sentry, but we add no Sentry
  breadcrumbs here either.

Feature flag
-----------
``features.image_input_enabled`` in config.yaml controls the feature.  The
env var ``ENABLE_IMAGE_INPUT=false`` overrides the yaml value to off.
When off (or when the brand CLIP index is missing) the endpoint returns 404.
"""
from __future__ import annotations

import io
import logging
import os
import uuid
from typing import TYPE_CHECKING, Annotated, Any

import pandas as pd
from fastapi import APIRouter, Depends, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

import api.deps as deps
from api.auth import get_current_user_id_or_demo
from api.budget_guard import apply_budget_guard, catalogue_prices
from api.demo.client_ip import get_client_ip
from api.schemas import ItemLink, ItemSummary, OutfitVariant
from src.agents.intent_parser import parse_intent
from src.agents.nearest import over_budget_reply
from src.agents.outfit.cart_links import build_cart_action
from src.agents.outfit.composer import compose_outfit_variants
from src.agents.outfit.image_anchor import find_anchor_from_image
from src.agents.outfit.rationale import generate_rationales, template_rationale
from src.retrieval.index_store import resolve_brand

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage

logger = logging.getLogger(__name__)
router = APIRouter(tags=["style"])

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MAX_UPLOAD_BYTES: int = 15 * 1024 * 1024  # 15 MB hard cap

# A small file can declare a huge image, so the byte cap does not bound the memory: a decode
# takes about 8 bytes per pixel (16 for WebP). 51 MP keeps 50 MP phone photos (8192 x 6144).
_MAX_IMAGE_PIXELS: int = 51_000_000

# The encoder scales the short side to 224 px, so its memory grows with the aspect ratio and
# not with the pixel count. Phone panoramas stay well under this.
_MAX_ASPECT_RATIO: int = 50

# Pillow format ids, the only decoders an upload can reach. "HEIF" is pillow-heif's id for
# .heic and .heif. Phone .jpg files with extra frames (MPO) are opened by the JPEG decoder.
_ALLOWED_FORMATS: tuple[str, ...] = ("JPEG", "PNG", "WEBP", "HEIF")

# ``detail.code`` of the two size refusals, so the site can say what is wrong with the photo
# (mirrored in frontend/lib/imageUpload.ts).
TOO_MANY_PIXELS: str = "too_many_pixels"
TOO_NARROW: str = "too_narrow"

_WIDER_BUDGETS = (2, 4, 8, 20, 100)  # tried in turn when nothing fits the stated budget
_DEFAULT_OCCASION: str = "casual"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _feature_enabled(config: dict) -> bool:
    """Return True when the image-input feature is active.

    Precedence: env var ENABLE_IMAGE_INPUT → config.yaml features.image_input_enabled.
    """
    env_val = os.environ.get("ENABLE_IMAGE_INPUT", "").lower()
    if env_val in ("0", "false", "no"):
        return False
    if env_val in ("1", "true", "yes"):
        return True
    return bool((config.get("features") or {}).get("image_input_enabled", True))


def _open_upload(data: bytes) -> PILImage:
    """Open *data* as one of ``_ALLOWED_FORMATS``, detected from the bytes.

    Raises HTTPException 413 when the image has more than ``_MAX_IMAGE_PIXELS`` pixels (read
    from the header, before any pixel is decoded) and 400 for anything else that is not a
    readable image of an allowed format. The pixel and aspect-ratio refusals carry a
    ``{code, message}`` detail. The returned image is already decoded.
    """
    from PIL import Image

    # Register HEIF opener before the PIL open attempt so .heic files work.
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except ImportError:
        pass  # HEIF support optional; non-HEIC formats still work

    try:
        img = Image.open(io.BytesIO(data), formats=_ALLOWED_FORMATS)
        too_many_pixels = img.width * img.height > _MAX_IMAGE_PIXELS
        if not too_many_pixels:
            if max(img.size) > _MAX_ASPECT_RATIO * min(img.size):
                raise HTTPException(
                    status_code=400,
                    detail={
                        "code": TOO_NARROW,
                        "message": f"Image is more than {_MAX_ASPECT_RATIO} times longer than wide.",
                    },
                )
            img.verify()  # checks the file structure; most formats are not decoded here
            # Re-open because verify() exhausts the stream
            img = Image.open(io.BytesIO(data), formats=_ALLOWED_FORMATS)
            img.load()  # a file that cannot be decoded is a bad upload, not an encoder failure
    except Image.DecompressionBombError:  # Pillow's own, higher limit, raised by open()
        too_many_pixels = True
    except HTTPException:
        raise
    except Exception as exc:
        logger.debug("Image validation failed: %s", exc)
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a supported image. Accepted: JPEG, PNG, WebP, HEIC/HEIF.",
        ) from exc
    if too_many_pixels:
        raise HTTPException(
            status_code=413,
            detail={
                "code": TOO_MANY_PIXELS,
                "message": f"Image exceeds the {_MAX_IMAGE_PIXELS // 1_000_000} million pixel limit.",
            },
        )
    return img


def _clip_model_id(config: dict) -> str:
    """Return the configured CLIP model id."""
    return str((config.get("clip") or {}).get("model", "clip-ViT-B-32"))


def _brand_index_exists(brand: str, config: dict) -> bool:
    """Return True when the brand's CLIP index files are present on disk."""
    from pathlib import Path

    clip_base = (
        Path(config.get("clip", {}).get("index_dir", "data/processed/clip"))
    )
    if not clip_base.is_absolute():
        from pathlib import Path as _P
        clip_base = _P(__file__).parent.parent.parent / clip_base
    idx_dir = clip_base / brand
    return (idx_dir / "clip.faiss").exists() and (idx_dir / "clip_article_ids.npy").exists()


def _resolve_gender(
    intent_gender: str | None,
    catalogue_df: pd.DataFrame,
    anchor_id: str,
    brand_cfg: Any,
) -> str:
    """Resolve which gender to steer outfit composition with.

    Precedence: intent_gender > the anchor item's own catalogue `gender` column
    > the brand's configured default.  Thin wrapper around
    ``src.agents.outfit.slots.resolve_look_gender`` — the SAME precedence logic
    used by graph.py's outfit_node for follow-up chat turns on this same
    image-upload anchor, so both entry points agree on gender for one session.
    ``session_gender`` is None here: this is the FIRST turn for a fresh upload,
    so there is no prior session context to consult yet.
    """
    from src.agents.outfit.slots import resolve_look_gender

    brand_default = (brand_cfg.gender_default if brand_cfg else "women") or "women"
    return resolve_look_gender(
        intent_gender=intent_gender,
        session_gender=None,
        catalogue_df=catalogue_df,
        anchor_id=anchor_id,
        brand_gender_default=brand_default,
    )


def _build_variant_response(variant: dict, brand: str) -> OutfitVariant:
    """Convert a compose_outfit look dict into an OutfitVariant schema object."""
    seed = variant.get("seed_item")
    complements = variant.get("complements") or []
    all_items = ([seed] if seed else []) + complements
    item_summaries = [ItemSummary.from_agent_item(it) for it in all_items]

    cart_action = build_cart_action(all_items, brand)
    cart_url = cart_action.get("cart_url")
    raw_links = cart_action.get("item_links") or []
    item_links: list[ItemLink] | None = (
        [
            ItemLink(
                article_id=lk["article_id"],
                name=lk["name"],
                buy_url=lk["buy_url"],
            )
            for lk in raw_links
        ]
        or None
    )

    return OutfitVariant(
        variant_id=variant.get("look_id") or "",
        label=variant.get("variant_label") or "Base",
        rationale=variant.get("outfit_rationale") or variant.get("rationale") or "",
        items=item_summaries,
        occasion=variant.get("occasion"),
        budget_total_inr=variant.get("budget_total_inr"),
        cart_url=cart_url,
        item_links=item_links,
        suppressed_slots=variant.get("suppressed_slots") or None,
    )


# ---------------------------------------------------------------------------
# POST /style/from-image
# ---------------------------------------------------------------------------


@router.post("/style/from-image")
async def post_style_from_image(
    request: Request,
    file: UploadFile,
    user_id: Annotated[str, Depends(get_current_user_id_or_demo)],
    conversation_id: Annotated[str | None, Form()] = None,
    message: Annotated[str | None, Form()] = None,
) -> JSONResponse:
    """Compose a look from an uploaded fashion image.

    Multipart upload: field name ``file``.
    Accepted formats: JPEG, PNG, WebP, HEIC/HEIF, detected from the file content.
    The declared content-type is ignored.
    Max size: 15 MB and 51 million pixels.
    Optional ``message`` text field is parsed for a budget cap ("under 2000")
    and an occasion ("for a party") using the same deterministic intent
    parser as POST /chat; both are echoed back as ``user_text`` in the
    response and used to steer ``compose_outfit_variants``.

    Returns the same payload shape as a chat outfit response:
    ``look_id``, ``occasion``, ``outfit_rationale``, ``outfit_variants``,
    ``items`` (seed + complements), ``cart_url``, ``item_links``,
    ``budget_total_inr``, ``user_text``.

    Returns 404 when image_input_enabled=false or the brand CLIP index is absent.
    Returns 400 for any other format, non-image bytes, or unreadable files.
    Returns 413 for files exceeding the 15 MB limit or the pixel limit.
    """
    # Normalise blank/whitespace-only text to None so downstream parsing and
    # the echoed "user_text" field are consistent regardless of how the
    # client sent an empty form field.
    message = message.strip() or None if message else None

    config = deps.get_config()
    # Resolve the active brand (single source of truth — see
    # src.retrieval.index_store.resolve_brand()'s docstring). This ensures
    # image search queries the cross-store CLIP index rather than falling
    # back to the legacy H&M-only index.
    brand = resolve_brand()

    # ── Demo guards (same as POST /chat) ──────────────────────────────────────
    if user_id.startswith("anon:"):
        # Always enforced (fail closed to in-process limits when the DB is unavailable).
        client_ip = get_client_ip(request)
        engine = deps.get_db_engine()
        from api.demo.guards import (
            check_daily_cap,
            check_daily_cost,
            check_ip_rate_limit,
            record_request,
        )

        ip_ok, ip_retry = check_ip_rate_limit(client_ip, brand, engine)
        if not ip_ok:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded",
                headers={"Retry-After": str(ip_retry)},
            )
        if not check_daily_cap(brand, engine) or not check_daily_cost(brand):
            raise HTTPException(
                status_code=429,
                detail="Demo limit reached for today — try again tomorrow.",
            )
        record_request(brand, engine)

    # ── Feature flag ───────────────────────────────────────────────────────────
    if not _feature_enabled(config):
        raise HTTPException(status_code=404, detail="Image style feature is disabled.")

    # ── Read upload bytes with size guard ─────────────────────────────────────
    upload_bytes = await file.read(_MAX_UPLOAD_BYTES + 1)
    if len(upload_bytes) > _MAX_UPLOAD_BYTES:
        del upload_bytes
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {_MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )

    # ── Validate the actual bytes: real format and pixel count ─────────────────
    pil_img = _open_upload(upload_bytes)

    # ── Privacy: discard raw bytes immediately after PIL opened the stream ────
    del upload_bytes  # buffer freed; PIL holds no reference to it after open()

    # One snapshot for the whole request (index build N stays consistent if a reload swaps N+1).
    snap = deps.get_snapshot_or_none()
    clip_entry = snap.clip if snap is not None else None

    # ── Feature: brand CLIP index must exist ──────────────────────────────────
    if clip_entry is None and not _brand_index_exists(brand, config):
        del pil_img
        raise HTTPException(
            status_code=404,
            detail=f"Image style feature is not available for brand '{brand}' (index not built).",
        )

    # ── CLIP encode + anchor retrieval ────────────────────────────────────────
    try:
        model_id = _clip_model_id(config)
        candidate_ids = find_anchor_from_image(
            pil_img,
            brand,
            top_k=5,
            model_id=model_id,
            clip_entry=clip_entry,
            # The snapshot's DataFrame is the public catalogue: only its ids may anchor a look.
            allowed_ids=snap.public_article_ids if snap is not None else None,
        )
    except RuntimeError as exc:
        logger.error("CLIP encoder error: %s", exc)
        raise HTTPException(status_code=503, detail="Image encoder not available.") from exc
    finally:
        del pil_img  # ensure image bytes are freed regardless of outcome

    if not candidate_ids:
        raise HTTPException(
            status_code=404,
            detail="No matching catalogue items found for the uploaded image.",
        )

    anchor_id = candidate_ids[0]

    # ── Compose outfit variants around the anchor ─────────────────────────────
    catalogue_df = snap.catalogue_df if snap is not None else deps.get_catalogue_df()
    retriever = snap.retriever if snap is not None else deps.get_retriever()

    from src.config.brand import get_brand_config

    try:
        brand_cfg = get_brand_config()
    except Exception:
        brand_cfg = None

    # Parse optional free-text message for a budget cap, an occasion, and a
    # gender using the same deterministic intent parser as POST /chat — no
    # duplicated regex/keyword logic here.
    occasion = _DEFAULT_OCCASION
    budget_max_inr: int | None = None
    intent_gender: str | None = None
    if message:
        intent = parse_intent(message)
        if intent.occasion is not None:
            occasion = intent.occasion
        budget_max_inr = intent.budget_max_inr
        intent_gender = intent.gender

    gender = _resolve_gender(intent_gender, catalogue_df, anchor_id, brand_cfg)

    # "Owned anchor" feature: the seed resolved from an uploaded photo is an item
    # the user already OWNS, never a catalogue item for sale. owned_anchor=True
    # stamps _owned on the seed in every variant; complements stay shoppable.
    variants = compose_outfit_variants(
        catalogue_df,
        retriever,
        seed_article_id=anchor_id,
        occasion_slug=occasion,
        gender=gender,
        budget_inr=budget_max_inr,
        brand_gender_default=gender,
        owned_anchor=True,
    )

    # Nothing fits next to the shopper's garment: the nearest pieces, labelled, never the garment alone.
    nearest: list[dict[str, Any]] = []
    if budget_max_inr and not any(v.get("complements") for v in variants):
        for factor in _WIDER_BUDGETS:
            wider = compose_outfit_variants(
                catalogue_df,
                retriever,
                seed_article_id=anchor_id,
                occasion_slug=occasion,
                gender=gender,
                budget_inr=budget_max_inr * factor,
                brand_gender_default=gender,
                owned_anchor=True,
            )[:1]
            nearest = [c for v in wider for c in v.get("complements") or []]
            if nearest:
                variants = [{**wider[0], "complements": [{**c, "_over_budget": True} for c in nearest]}]
                break

    variants = apply_budget_guard(
        {"outfit_variants": variants, "new_items_this_turn": True},
        message or "",
        catalogue_prices(catalogue_df),
    )["outfit_variants"]

    # ── Grounded rationale generation ─────────────────────────────────────────
    llm = deps.get_llm()
    try:
        rationales = generate_rationales(variants, llm, occasion=occasion, gender=gender)
        for look, rat in zip(variants, rationales):
            look["outfit_rationale"] = rat
    except Exception as exc:
        logger.warning("Rationale generation failed (%s); using template rationale.", exc)
        for look in variants:
            if not look.get("outfit_rationale"):
                look["outfit_rationale"] = template_rationale(look)

    if nearest and budget_max_inr:  # a fixed text, so that the model cannot present them as a match
        over = [c for c in variants[0]["complements"] if c.get("_over_budget")]
        if over:
            variants[0]["outfit_rationale"] = over_budget_reply(over, budget_max_inr, look=True)

    # ── Build response payload ────────────────────────────────────────────────
    outfit_variants = [_build_variant_response(v, brand) for v in variants]
    base = variants[0] if variants else {}
    base_seed = base.get("seed_item")
    base_complements = base.get("complements") or []
    all_base_items = ([base_seed] if base_seed else []) + base_complements

    cart_action = build_cart_action(all_base_items, brand)

    # ── Persist session so follow-up chat turns can resume context ────────────
    # Generate a fresh conversation_id when the client did not supply one.
    cid = conversation_id or str(uuid.uuid4())
    _is_anon = user_id.startswith("anon:")
    try:
        from api.routes.chat import _DEMO_SESSIONS

        store = deps.get_session_store()
        # Compose a minimal session state in the same shape as _persist_result
        # in chat.py so that a follow-up POST /chat or WS /chat/stream can load
        # it and resume with the image outfit as context.
        if _is_anon:
            existing = _DEMO_SESSIONS.get(cid) or {}
        else:
            existing = store.get(cid, user_id) or {}

        existing.update(
            {
                "retrieved_items": all_base_items,
                "look_id": base.get("look_id"),
                "occasion": occasion,
                "look_gender": gender,
                "budget_total_inr": base.get("budget_total_inr"),
                "outfit_rationale": base.get("outfit_rationale"),
                "filters": {"gender": gender, **({"price_max": budget_max_inr} if budget_max_inr else {})},
                "new_items_this_turn": True,
                "anchor_article_id": anchor_id,
                # "Owned anchor": image uploads are always owned by default — a
                # follow-up "Style this" / re-compose must not re-tag this item
                # as buyable. See graph.py outfit_node and src/agents/state.py.
                "anchor_is_owned": True,
            }
        )
        if message:
            existing["last_user_text"] = message
        # Ensure ConversationMemory exists so _build_invoke_state in chat.py
        # does not KeyError on session["_memory"] when resuming this session.
        if "_memory" not in existing:
            from src.memory.conversation import ConversationMemory

            llm = deps.get_llm()
            config = deps.get_config()
            existing["_memory"] = ConversationMemory(llm, config)
        if "messages" not in existing:
            existing["messages"] = []

        if _is_anon:
            _DEMO_SESSIONS[cid] = existing
        else:
            store.set(cid, existing, user_id)
    except Exception as _sess_exc:
        # Session persistence is best-effort; never fail the image response.
        logger.warning("image session persist failed: %s", _sess_exc)

    payload = {
        "conversation_id": cid,
        "anchor_article_id": anchor_id,
        "look_id": base.get("look_id"),
        "occasion": occasion,
        "gender": gender,
        "outfit_rationale": base.get("outfit_rationale"),
        "outfit_variants": [v.model_dump() for v in outfit_variants],
        "items": [ItemSummary.from_agent_item(it).model_dump() for it in all_base_items],
        "cart_url": cart_action.get("cart_url"),
        "item_links": cart_action.get("item_links"),
        "budget_total_inr": base.get("budget_total_inr"),
        "user_text": message,
        "suppressed_slots": base.get("suppressed_slots") or None,
    }

    return JSONResponse(content=payload)
