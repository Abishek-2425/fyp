import { test, expect } from '@playwright/test';

test.describe('Dashboard & Core Controls Verification', () => {
  const consoleErrors: string[] = [];

  test.beforeEach(async ({ page }) => {
    consoleErrors.length = 0;
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text());
      }
    });
  });

  test('01.1 Dashboard loads successfully with clean layout and connected backend', async ({ page }) => {
    await page.goto('/');

    // Verify title and header
    await expect(page).toHaveTitle(/Multilingual Voice RAG Assistant/i);
    await expect(page.getByText('Multilingual Retrieval-Augmented Generation')).toBeVisible();

    // Verify backend status indicator transitions to Connected
    const statusBtn = page.locator('header').getByRole('button', { name: /Connected/i });
    await expect(statusBtn).toBeVisible({ timeout: 10000 });

    // Verify AI Architecture telemetry badges in header
    await expect(page.locator('header').getByText('gemini-3.5-transcribe')).toBeVisible();
    await expect(page.locator('header').getByText('gemini-2.5-flash')).toBeVisible();
    await expect(page.locator('header').getByText('gemini-3.8-flash-tts')).toBeVisible();

    // Capture main dashboard screenshot
    await page.screenshot({ path: 'e2e-screenshots/01_dashboard_loaded.png', fullPage: true });

    // Verify no unhandled console errors
    expect(consoleErrors.filter(e => !e.includes('favicon'))).toHaveLength(0);
  });

  test('01.2 Language Selector toggles English, Tamil, Hindi, and Auto Detect', async ({ page }) => {
    await page.goto('/');

    const autoBtn = page.getByRole('button', { name: 'Auto Detect (Automatic)' });
    const enBtn = page.getByRole('button', { name: 'English (English)' });
    const taBtn = page.getByRole('button', { name: 'Tamil (தமிழ்)' });
    const hiBtn = page.getByRole('button', { name: 'Hindi (हिन्दी)' });

    await expect(autoBtn).toBeVisible();
    await expect(enBtn).toBeVisible();
    await expect(taBtn).toBeVisible();
    await expect(hiBtn).toBeVisible();

    // Select English
    await enBtn.click();
    await expect(enBtn).toHaveClass(/bg-slate-900/);

    // Select Tamil
    await taBtn.click();
    await expect(taBtn).toHaveClass(/bg-slate-900/);

    // Select Hindi
    await hiBtn.click();
    await expect(hiBtn).toHaveClass(/bg-slate-900/);

    // Return to Auto Detect
    await autoBtn.click();
    await expect(autoBtn).toHaveClass(/bg-slate-900/);

    await page.screenshot({ path: 'e2e-screenshots/01_language_selector.png' });
  });

  test('01.3 Mode switching between Voice Query and Text Query tabs', async ({ page }) => {
    await page.goto('/');

    const voiceTab = page.getByRole('button', { name: /Voice Query/i });
    const textTab = page.getByRole('button', { name: /Text Query/i });

    // Initial state: Voice Query active
    await expect(page.getByRole('button', { name: /Record/i })).toBeVisible();

    // Switch to Text Query
    await textTab.click();
    const textarea = page.locator('textarea');
    await expect(textarea).toBeVisible();
    await expect(textarea).toBeEditable();

    // Verify sample prompts are visible in Text Query tab
    await expect(page.getByText('Sample queries:')).toBeVisible();
    const sampleChip = page.getByText(/What are the rules/i).first();
    await expect(sampleChip).toBeVisible();

    // Clicking sample chip populates textarea
    await sampleChip.click();
    await expect(textarea).not.toHaveValue('');

    // Switch back to Voice Query
    await voiceTab.click();
    await expect(page.getByRole('button', { name: /Record/i })).toBeVisible();

    await page.screenshot({ path: 'e2e-screenshots/01_tab_switching.png' });
  });

  test('01.4 Knowledge Base modal opens, displays index stats, and closes', async ({ page }) => {
    await page.goto('/');

    const kbButton = page.getByRole('button', { name: /Knowledge Base/i });
    await expect(kbButton).toBeVisible();
    await kbButton.click();

    // Verify modal overlay and header
    const modal = page.locator('div[role="dialog"]');
    await expect(modal).toBeVisible();
    await expect(modal.getByText('Knowledge Base & Document Index')).toBeVisible();

    // Verify telemetry metrics bar inside modal
    await expect(modal.getByText('Total Documents')).toBeVisible();
    await expect(modal.getByText('Total Chunks')).toBeVisible();
    await expect(modal.getByText('Dimension')).toBeVisible();

    // Verify document table and upload area
    await expect(modal.getByText('Upload PDF or Word Document')).toBeVisible();
    await expect(modal.getByText(/Indexed Documents \(\d+\)/)).toBeVisible();

    await page.screenshot({ path: 'e2e-screenshots/01_knowledge_base_modal.png' });

    // Close modal via close button
    const closeBtn = modal.locator('button').first();
    await closeBtn.click();
    await expect(modal).not.toBeVisible();
  });
});
