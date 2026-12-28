/** `detail.code` of the two size refusals of POST /style/from-image (api/routes/image_style.py). */
const MESSAGE_BY_CODE: ReadonlyMap<string, string> = new Map([
  [
    "too_many_pixels",
    "This photo's resolution is too high (max 51 megapixels). Please try a smaller version of it.",
  ],
  ["too_narrow", "This image is too long and narrow. Please crop it and try again."],
])

/** The refusal's `detail.code`, or null when the body is not the expected JSON. */
export async function uploadErrorCode(res: Pick<Response, "json">): Promise<string | null> {
  try {
    const body = (await res.json()) as { detail?: { code?: unknown } } | null
    const code = body?.detail?.code
    return typeof code === "string" ? code : null
  } catch {
    return null // an HTML error page, an empty body: the status alone decides
  }
}

/** The user-facing message for a refused /style/from-image upload. */
export function imageUploadErrorMessage(status: number, code: string | null = null): string {
  const byCode = code === null ? undefined : MESSAGE_BY_CODE.get(code)
  if (byCode) return byCode
  if (status === 413) return "Image too large (max 15 MB). Please try a smaller file."
  if (status === 400) return "That doesn't look like a supported image (JPEG, PNG, WebP, HEIC)."
  if (status === 404) return "Image styling isn't available right now — try typing your request instead."
  if (status === 429) return "Rate limited — please wait a moment and try again."
  return `Something went wrong (${status}). Please try again.`
}
