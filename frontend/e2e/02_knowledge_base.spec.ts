import { test, expect } from '@playwright/test';
import path from 'path';

test.describe('Knowledge Base Ingestion & Management Verification', () => {
  const pdfFixture = path.resolve('e2e-fixtures/sample_e2e.pdf');
  const docxFixture = path.resolve('e2e-fixtures/sample_e2e.docx');

  test('02.1 Upload and auto-index PDF document, verify indexing, and delete cleanly', async ({ page }) => {
    await page.goto('/');

    // Open Knowledge Base Modal
    await page.getByRole('button', { name: /Knowledge Base/i }).click();
    const modal = page.locator('div[role="dialog"]');
    await expect(modal).toBeVisible();

    // Setup dialog listener to accept confirmation
    page.on('dialog', async (dialog) => {
      await dialog.accept();
    });

    // 1. Upload PDF
    const fileInput = modal.locator('#doc-upload-input');
    await fileInput.setInputFiles(pdfFixture);

    // Verify upload and indexing success message
    await expect(modal.getByText(/Successfully uploaded and indexed "sample_e2e\.pdf"/i)).toBeVisible({
      timeout: 30000,
    });

    // Verify document appears in the inventory table
    const pdfRow = modal.locator('tr').filter({ hasText: 'sample_e2e.pdf' }).first();
    await expect(pdfRow).toBeVisible();
    await expect(pdfRow.getByText('Indexed')).toBeVisible();

    await page.screenshot({ path: 'e2e-screenshots/02_pdf_indexed.png' });

    // 2. Upload DOCX
    await fileInput.setInputFiles(docxFixture);

    // Verify DOCX indexed
    await expect(modal.getByText(/Successfully uploaded and indexed "sample_e2e\.docx"/i)).toBeVisible({
      timeout: 30000,
    });

    const docxRow = modal.locator('tr').filter({ hasText: 'sample_e2e.docx' }).first();
    await expect(docxRow).toBeVisible();
    await expect(docxRow.getByText('Indexed')).toBeVisible();

    await page.screenshot({ path: 'e2e-screenshots/02_docx_indexed.png' });

    // 3. Delete DOCX
    const currentDocxRow = modal.locator('tr').filter({ hasText: 'sample_e2e.docx' }).first();
    await currentDocxRow.locator('button[title*="Delete"]').click();
    await expect(modal.getByText(/Deleted "sample_e2e\.docx"/i)).toBeVisible({ timeout: 15000 });

    // 4. Delete PDF
    const currentPdfRow = modal.locator('tr').filter({ hasText: 'sample_e2e.pdf' }).first();
    await currentPdfRow.locator('button[title*="Delete"]').click();
    await expect(modal.getByText(/Deleted "sample_e2e\.pdf"/i)).toBeVisible({ timeout: 15000 });

    await page.screenshot({ path: 'e2e-screenshots/02_clean_after_delete.png' });

    // Close modal
    await modal.locator('button').first().click();
    await expect(modal).not.toBeVisible();
  });
});
