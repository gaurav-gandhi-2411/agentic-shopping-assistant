import { describe, expect, it } from "vitest"
import { imageUploadErrorMessage, uploadErrorCode } from "./imageUpload"

describe("imageUploadErrorMessage", () => {
  it("names the real reason for the two size refusals, not the 15 MB limit", () => {
    expect(imageUploadErrorMessage(413, "too_many_pixels")).toContain("max 51 megapixels")
    expect(imageUploadErrorMessage(400, "too_narrow")).toContain("too long and narrow")
  })

  it("falls back to the status for no code, an unknown code and an inherited key", () => {
    for (const code of [null, "other", "toString"]) {
      expect(imageUploadErrorMessage(413, code)).toContain("max 15 MB")
      expect(imageUploadErrorMessage(400, code)).toContain("supported image")
    }
    expect(imageUploadErrorMessage(503)).toBe("Something went wrong (503). Please try again.")
  })
})

describe("uploadErrorCode", () => {
  const body = (value: unknown) => ({ json: async () => value })

  it("reads detail.code", async () => {
    expect(await uploadErrorCode(body({ detail: { code: "too_narrow" } }))).toBe("too_narrow")
  })

  it("is null for a text detail, other shapes and a body that is not JSON", async () => {
    for (const v of [{ detail: "File exceeds the 15 MB limit." }, { detail: { code: 7 } }, {}, null, []]) {
      expect(await uploadErrorCode(body(v))).toBeNull()
    }
    const broken = { json: () => Promise.reject(new SyntaxError("not JSON")) }
    expect(await uploadErrorCode(broken)).toBeNull()
  })
})
