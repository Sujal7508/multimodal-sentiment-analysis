import { expect, test } from "@playwright/test";

// Runs against the real stack (backend in MODEL_BACKEND=mock mode in CI).
test.describe("sentiment flow", () => {
  test("analyze button is disabled until input is given", async ({ page }) => {
    await page.goto("/");
    const button = page.getByRole("button", { name: "Analyze" });
    await expect(button).toBeDisabled();
    await page.getByPlaceholder("How are you feeling?").fill("hello");
    await expect(button).toBeEnabled();
  });

  test("text prediction shows result and lands in history", async ({ page }) => {
    await page.goto("/");
    await page.getByPlaceholder("How are you feeling?").fill("I love this project, it is awesome");
    await page.getByRole("button", { name: "Analyze" }).click();

    await expect(page.getByTestId("result-label")).toHaveText("positive");
    await expect(page.getByRole("meter", { name: "positive score" })).toBeVisible();
    await expect(page.getByRole("region", { name: "History" }).getByRole("row")).not.toHaveCount(1);
  });

  test("multimodal upload with image", async ({ page }) => {
    await page.goto("/");
    await page.getByPlaceholder("How are you feeling?").fill("terrible day");
    await page.getByLabel("Face image").setInputFiles({
      name: "face.png",
      mimeType: "image/png",
      buffer: Buffer.from(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
        "base64",
      ),
    });
    await page.getByRole("button", { name: "Analyze" }).click();
    await expect(page.getByRole("region", { name: "Result" })).toContainText("image");
  });

  test("shows API errors", async ({ page }) => {
    await page.route("**/api/v1/predict/multimodal", (route) =>
      route.fulfill({ status: 500, json: { detail: "model unavailable" } }),
    );
    await page.goto("/");
    await page.getByPlaceholder("How are you feeling?").fill("hi");
    await page.getByRole("button", { name: "Analyze" }).click();
    await expect(page.getByRole("alert")).toHaveText("model unavailable");
  });
});
