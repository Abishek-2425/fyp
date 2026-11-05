import { test, expect } from '@playwright/test';
import path from 'path';

test.describe('Error Handling & Client-Side Defensive Validations', () => {
  const invalidFile = path.resolve('e2e-fixtures/invalid_file.txt');

  test('05.1 Empty text submission triggers client validation alert', async ({ page }) => {
    await page.goto('/');

    // Switch to Text Query
    await page.getByRole('button', { name: /Text Query/i }).click();

    // Leave textarea empty and click Submit Question
    await page.getByRole('button', { name: /Submit Question/i }).click();

    // Verify error banner
    await expect(page.getByText('Please enter a question before submitting.')).toBeVisible();

    await page.screenshot({ path: 'e2e-screenshots/05_empty_text_validation.png' });

    // Dismiss error
    await page.getByRole('button', { name: /Dismiss/i }).click();
    await expect(page.getByText('Please enter a question before submitting.')).not.toBeVisible();
  });

  test('05.2 Invalid audio format upload triggers format alert', async ({ page }) => {
    await page.goto('/');

    // Select Voice Query
    await page.getByRole('button', { name: /Voice Query/i }).click();

    // Upload .txt file into audio input
    const fileInput = page.locator('input[type="file"][accept*="audio"]');
    await fileInput.setInputFiles(invalidFile);

    // Verify format error alert
    await expect(page.getByText(/Unsupported audio format '\.txt'/i)).toBeVisible();

    await page.screenshot({ path: 'e2e-screenshots/05_invalid_audio_format.png' });
  });
});
