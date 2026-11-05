import { test, expect } from '@playwright/test';

test.describe('Multilingual Text Queries & Pipeline Orchestration', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/');
    // Switch to Text Query Tab
    await page.getByRole('button', { name: /Text Query/i }).click();
    await expect(page.locator('textarea')).toBeVisible();
  });

  test('03.1 English text query in Auto Detect mode', async ({ page }) => {
    // Ensure Auto Detect is selected
    await page.getByRole('button', { name: /Auto Detect/i }).click();

    const textarea = page.locator('textarea');
    await textarea.fill('What is the capital of Tamil Nadu?');

    // Intercept backend /assistant/ask request
    const requestPromise = page.waitForRequest(req =>
      req.url().includes('/assistant/ask') && req.method() === 'POST'
    );
    const responsePromise = page.waitForResponse(res =>
      res.url().includes('/assistant/ask')
    );

    await page.getByRole('button', { name: /Submit Question/i }).click();

    const request = await requestPromise;
    expect(request.postDataJSON()).toMatchObject({
      question: 'What is the capital of Tamil Nadu?',
      language: 'auto',
    });

    const response = await responsePromise;
    const status = response.status();

    if (status === 200) {
      // Grounded answer returned
      await expect(page.getByText('Grounded Assistant Answer')).toBeVisible({ timeout: 15000 });
      await expect(page.getByText('Submitted Question')).toBeVisible();
    } else {
      // 502 / 429 quota exhaustion handled cleanly
      await expect(page.locator('div').filter({ hasText: /Query Processing Notice:/i }).first()).toBeVisible({ timeout: 15000 });
      // Dismiss error
      await page.getByRole('button', { name: /Dismiss/i }).click();
    }

    // Verify UI returned to interactive state
    await expect(page.getByRole('button', { name: /Submit Question/i })).toBeEnabled();
    await page.screenshot({ path: 'e2e-screenshots/03_english_text_query.png', fullPage: true });
  });

  test('03.2 Tamil text query with native script detection', async ({ page }) => {
    // Select Auto Detect mode to verify automatic Unicode script detection
    await page.getByRole('button', { name: /Auto Detect/i }).click();

    const textarea = page.locator('textarea');
    await textarea.fill('தமிழ்நாட்டின் தலைநகரம் எது?');

    const requestPromise = page.waitForRequest(req =>
      req.url().includes('/assistant/ask') && req.method() === 'POST'
    );
    const responsePromise = page.waitForResponse(res =>
      res.url().includes('/assistant/ask')
    );

    await page.getByRole('button', { name: /Submit Question/i }).click();

    const request = await requestPromise;
    expect(request.postDataJSON()).toMatchObject({
      question: 'தமிழ்நாட்டின் தலைநகரம் எது?',
      language: 'auto',
    });

    const response = await responsePromise;
    const status = response.status();

    if (status === 200) {
      await expect(page.getByText('Grounded Assistant Answer')).toBeVisible({ timeout: 15000 });
    } else {
      await expect(page.locator('div').filter({ hasText: /Query Processing Notice:/i }).first()).toBeVisible({ timeout: 15000 });
      await page.getByRole('button', { name: /Dismiss/i }).click();
    }

    await expect(page.getByRole('button', { name: /Submit Question/i })).toBeEnabled();
    await page.screenshot({ path: 'e2e-screenshots/03_tamil_text_query.png', fullPage: true });
  });

  test('03.3 Hindi text query with explicit Hindi language selection', async ({ page }) => {
    // Select Hindi explicitly
    await page.getByRole('button', { name: /Hindi/i }).click();

    const textarea = page.locator('textarea');
    await textarea.fill('भारत की राजधानी क्या है?');

    const requestPromise = page.waitForRequest(req =>
      req.url().includes('/assistant/ask') && req.method() === 'POST'
    );
    const responsePromise = page.waitForResponse(res =>
      res.url().includes('/assistant/ask')
    );

    await page.getByRole('button', { name: /Submit Question/i }).click();

    const request = await requestPromise;
    expect(request.postDataJSON()).toMatchObject({
      question: 'भारत की राजधानी क्या है?',
      language: 'hi',
    });

    const response = await responsePromise;
    const status = response.status();

    if (status === 200) {
      await expect(page.getByText('Grounded Assistant Answer')).toBeVisible({ timeout: 15000 });
    } else {
      await expect(page.locator('div').filter({ hasText: /Query Processing Notice:/i }).first()).toBeVisible({ timeout: 15000 });
      await page.getByRole('button', { name: /Dismiss/i }).click();
    }

    await expect(page.getByRole('button', { name: /Submit Question/i })).toBeEnabled();
    await page.screenshot({ path: 'e2e-screenshots/03_hindi_text_query.png', fullPage: true });
  });
});
