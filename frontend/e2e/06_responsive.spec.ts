import { test, expect } from '@playwright/test';

test.describe('Responsive Layout & Viewport Scaling Verification', () => {
  const viewports = [
    { name: 'desktop_1920x1080', width: 1920, height: 1080 },
    { name: 'laptop_1366x768', width: 1366, height: 768 },
    { name: 'tablet_768x1024', width: 768, height: 1024 },
  ];

  for (const vp of viewports) {
    test(`06.x Viewport ${vp.name} (${vp.width}x${vp.height}) has no horizontal overflow`, async ({ page }) => {
      await page.setViewportSize({ width: vp.width, height: vp.height });
      await page.goto('/');

      // Wait for backend indicator
      await expect(page.locator('header').getByRole('button', { name: /Connected/i })).toBeVisible({ timeout: 10000 });

      // Verify no horizontal overflow
      const isOverflowing = await page.evaluate(() => {
        return document.documentElement.scrollWidth > window.innerWidth;
      });
      expect(isOverflowing).toBe(false);

      // Verify header, tabs, and query card are within viewport bounds
      await expect(page.getByRole('button', { name: /Voice Query/i })).toBeVisible();
      await expect(page.getByRole('button', { name: /Text Query/i })).toBeVisible();

      // Capture screenshot
      await page.screenshot({ path: `e2e-screenshots/06_viewport_${vp.name}.png`, fullPage: true });

      // Test Knowledge Base modal scaling on this viewport
      await page.getByRole('button', { name: /Knowledge Base/i }).click();
      const modal = page.locator('div[role="dialog"]');
      await expect(modal).toBeVisible();
      await expect(modal.getByText('Knowledge Base & Document Index')).toBeVisible();

      await page.screenshot({ path: `e2e-screenshots/06_modal_${vp.name}.png` });

      // Close modal
      await modal.locator('button').first().click();
      await expect(modal).not.toBeVisible();
    });
  }
});
