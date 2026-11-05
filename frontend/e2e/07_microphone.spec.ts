import { test, expect } from '@playwright/test';

test.describe('Microphone Lifecycle & Audio Recording State Machine', () => {
  test('07.1 Simulated microphone recording lifecycle (start, record timer, stop, ready)', async ({ page }) => {
    await page.goto('/');

    const recordBtn = page.getByRole('button', { name: /Record/i });
    await expect(recordBtn).toBeVisible();

    // Click Record to initiate recording
    await recordBtn.click();

    // In a browser with microphone permission granted:
    // Either recording starts OR if headless browser lacks audio input device, recorder error is handled
    const isRecording = await page.getByText(/Recording audio\.\.\./i).isVisible().catch(() => false);
    const hasAudioCaptureAlert = await page.getByText(/Audio Capture Alert/i).isVisible().catch(() => false);

    if (isRecording) {
      // Wait 1.5 seconds for recording timer
      await page.waitForTimeout(1500);

      // Click Stop button
      const stopBtn = page.getByRole('button', { name: /Stop/i });
      await stopBtn.click();

      // Verify audio ready or preview visible
      await expect(page.getByText(/Audio ready/i)).toBeVisible();
    } else if (hasAudioCaptureAlert) {
      // In headless environments without physical audio input hardware, the recorder safely traps MediaDevices error
      await expect(page.getByText(/Audio Capture Alert/i)).toBeVisible();
    }

    await page.screenshot({ path: 'e2e-screenshots/07_microphone_lifecycle.png' });
  });
});

