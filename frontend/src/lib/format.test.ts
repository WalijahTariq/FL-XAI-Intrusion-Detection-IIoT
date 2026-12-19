import { describe, expect, it } from "vitest";
import { correctnessText, formToRecord, pct, verdictReason, verdictTitle } from "./format";

describe("format helpers", () => {
  it("formats percentages", () => {
    expect(pct(0.9461)).toBe("94.61%");
    expect(pct(0.5, 1)).toBe("50.0%");
    expect(pct(null)).toBe("—");
  });

  it("titles each verdict kind", () => {
    expect(verdictTitle("normal", "Normal")).toBe("Normal traffic");
    expect(verdictTitle("attack", "DDoS_UDP")).toBe("Attack: DDoS_UDP");
    expect(verdictTitle("unknown", "Unknown attack")).toBe("Unknown attack");
  });

  it("explains an unknown answer with the threshold", () => {
    const text = verdictReason("unknown", "Zero_Day", 0.38, 0.45);
    expect(text).toContain("38.0%");
    expect(text).toContain("45.0%");
    expect(text).toContain("Zero_Day");
  });

  it("describes correctness only when the true label is known", () => {
    expect(correctnessText(true, "XSS")).toBe("Correct (true label: XSS)");
    expect(correctnessText(false, "XSS")).toBe("Wrong (true label: XSS)");
    expect(correctnessText(null, null)).toBe("");
  });

  it("keeps typed values as text and drops empty fields", () => {
    expect(formToRecord({ "tcp.flags": " 24 ", "mqtt.protoname": "0.0", "http.response": "" }))
      .toEqual({ "tcp.flags": "24", "mqtt.protoname": "0.0" });
  });
});
