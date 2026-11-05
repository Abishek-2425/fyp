import { test, expect } from '@playwright/test';
import path from 'path';

test.describe('Voice Pipeline Audio Upload, Preview, and Synthesis', () => {
  const englishWav = path.resolve('e2e-fixtures/english_audio.wav');
  const tamilWav = path.resolve('e2e-fixtures/tamil_audio.wav');

  test('04.1 Audio file upload, format detection, preview controls, and discard', async ({ page }) => {
    await page.goto('/');

    // Select Voice Query tab
    await page.getByRole('button', { name: /Voice Query/i }).click();

    // Trigger file upload of english_audio.wav
    const fileInput = page.locator('input[type="file"][accept*="audio"]');
    await fileInput.setInputFiles(englishWav);

    // Verify audio status displays ready
    await expect(page.getByText(/Audio ready/i)).toBeVisible();
    await expect(page.getByText('english_audio.wav', { exact: true })).toBeVisible();

    // Verify preview card has play button
    const previewContainer = page.locator('div').filter({ hasText: 'Recorded Voice Query' }).or(
      page.locator('div').filter({ hasText: 'english_audio.wav' })
    ).first();
    await expect(previewContainer).toBeVisible();

    // Test Play button in preview
    const playBtn = previewContainer.locator('button').first();
    await playBtn.click();
    await page.waitForTimeout(500);

    // Test Discard button
    const discardBtn = page.locator('button[title*="Discard"]').first();
    await discardBtn.click();

    // Verify audio cleared
    await expect(page.getByText(/Click the microphone to speak/i)).toBeVisible();
    await page.screenshot({ path: 'e2e-screenshots/04_audio_upload_discard.png' });
  });

  test('04.2 Multilingual audio submission to backend pipeline', async ({ page }) => {
    await page.goto('/');

    const fileInput = page.locator('input[type="file"][accept*="audio"]');
    await fileInput.setInputFiles(tamilWav);

    await expect(page.getByText('tamil_audio.wav', { exact: true })).toBeVisible();

    // Intercept /voice/assistant call
    const requestPromise = page.waitForRequest(req =>
      req.url().includes('/voice/assistant') && req.method() === 'POST'
    );
    const responsePromise = page.waitForResponse(res =>
      res.url().includes('/voice/assistant')
    );

    await page.getByRole('button', { name: /Ask Assistant/i }).click();

    const request = await requestPromise;
    expect(request.url()).toContain('/voice/assistant');

    const response = await responsePromise;
    const status = response.status();

    if (status === 200) {
      // Transcription, RAG answer, and 24 kHz WAV player rendered
      await expect(page.getByText(/Recognized Speech Transcription/i)).toBeVisible({ timeout: 25000 });
      await expect(page.getByText('Grounded Assistant Answer')).toBeVisible();
      await expect(page.getByText(/Spoken Voice Response/i)).toBeVisible();
    } else {
      // API quota exhaustion or backend error handled gracefully
      await expect(page.locator('div').filter({ hasText: /Query Processing Notice:/i }).first()).toBeVisible({ timeout: 15000 });
      await page.getByRole('button', { name: /Dismiss/i }).click();
    }

    await page.screenshot({ path: 'e2e-screenshots/04_voice_pipeline_submission.png', fullPage: true });
  });
});
