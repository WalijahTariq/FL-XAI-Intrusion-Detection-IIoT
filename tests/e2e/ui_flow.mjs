// Browser E2E test of the Next.js UI (Playwright): register -> detect a
// never-seen attack with the zero-day demo model -> see "Unknown attack" ->
// find it in "My results". Saves screenshots to e2e-screenshots/.
//   npx playwright install chromium && node tests/e2e/ui_flow.mjs [http://localhost:3000]
import { chromium } from "playwright";
import { mkdirSync } from "node:fs";

const web = (process.argv[2] ?? "http://localhost:3000").replace(/\/+$/, "");
const out = "e2e-screenshots";
mkdirSync(out, { recursive: true });

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
const fail = async (msg) => {
  console.error(`[FAIL] ${msg}`);
  await page.screenshot({ path: `${out}/failure.png`, fullPage: true });
  await browser.close();
  process.exit(1);
};

try {
  await page.goto(`${web}/`);
  await page.waitForSelector(".stat-value", { timeout: 30000 });
  await page.screenshot({ path: `${out}/1-dashboard.png`, fullPage: true });
  console.log("[ok]   dashboard shows research results from the PHP API");

  await page.goto(`${web}/register/`);
  await page.fill("input[name=name]", "UI Test");
  await page.fill("input[name=email]", `ui-${Date.now()}@example.com`);
  await page.fill("input[name=password]", "secret123");
  await page.click("button[type=submit]");
  await page.waitForURL("**/detect/", { timeout: 30000 });
  console.log("[ok]   register and log in through the UI");

  await page.waitForSelector("optgroup", { state: "attached", timeout: 30000 });
  await page.click("text=Zero-day demo");
  const held = await page.$eval("optgroup[label*='never seen'] option", (o) => o.value);
  await page.selectOption("select", held);
  await page.waitForSelector("[data-testid=verdict]", { timeout: 30000 });
  const verdict = await page.innerText(".verdict-title");
  await page.screenshot({ path: `${out}/2-detect-unknown-attack.png` });
  if (verdict.trim() === "Normal traffic") await fail(`never-seen attack was called Normal`);
  console.log(`[ok]   never-seen attack answered: ${verdict}`);

  await page.goto(`${web}/history/`);
  await page.waitForSelector("tbody tr", { timeout: 30000 });
  await page.screenshot({ path: `${out}/3-history.png` });
  console.log("[ok]   result saved and listed in My results");

  await page.goto(`${web}/catalog/?id=DDoS_TCP`);
  await page.waitForSelector("text=Detect this record", { timeout: 30000 });
  await page.screenshot({ path: `${out}/4-catalog-details.png` });
  console.log("[ok]   catalog details page");

  if (errors.length) await fail(`page errors: ${errors.join("; ")}`);
  console.log("\nUI end-to-end test passed.");
  await browser.close();
} catch (e) {
  await fail(String(e));
}
