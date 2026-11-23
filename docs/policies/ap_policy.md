# Nordlicht Maschinenbau GmbH - Accounts Payable Policy (sample, v2.3)

This is a fictional sample policy used to ground the InvoiceIQ policy agent.

## AP-1 Three-way match requirement
Every supplier invoice that references a purchase order must be matched against the PO and the goods receipt before it is approved for payment. Invoices are only payable for quantities that have been received. Required action: hold any invoice whose lines cannot be matched to the PO and goods receipt until purchasing confirms the match.

## AP-2 Price variance tolerance
An invoice unit price may exceed the PO unit price by at most 2 percent per line. Variances above the tolerance must not be paid at the invoiced price. Required action: approve payment at the PO price only (short-pay) and request a credit note or corrected invoice from the supplier for the difference. Buyers may approve a higher price only with a PO amendment.

## AP-3 Quantity variance and over-billing
The invoiced quantity must not exceed the quantity received on the goods receipt. Over-billed quantities are not payable. Required action: request a corrected invoice or credit note for the quantity above the goods receipt; do not pay the excess quantity.

## AP-4 Partial deliveries
When a goods receipt shows that only part of the ordered quantity was delivered, the supplier may invoice only the delivered quantity. Invoices for the full ordered quantity before full delivery must be put on hold. Required action: hold the invoice, ask the supplier to invoice only the delivered quantity (or wait for the remaining goods receipt), and notify the requester.

## AP-5 Duplicate invoices
An invoice is a suspected duplicate when the same supplier submits an invoice with the same or a near-identical invoice number, amount and line content as an invoice already received, including re-submissions with an altered invoice number or a few days' date shift. Required action: do not pay; block the invoice, link it to the original document and confirm with the supplier only via the contact in the vendor master. Duplicate payments must be reported to the AP lead.

## AP-6 Bank detail changes (payment-diversion fraud)
A change of supplier bank details printed on an invoice is never accepted from the invoice itself, from an email, or from the contact details on the invoice. Required action: block payment, do not use any phone number or email address from the invoice, and verify the change by calling the supplier on the phone number held in the vendor master (call-back verification). The vendor master may only be updated by Master Data after the call-back is documented, under four-eyes approval.

## AP-7 Unknown or unverified suppliers
Invoices from suppliers that are not in the vendor master, whose VAT ID cannot be validated in VIES, or whose name only resembles an existing supplier (look-alike names) must not be paid. Required action: reject the invoice and escalate to Procurement and Compliance; do not contact the sender with payment information. New suppliers must be onboarded through the supplier onboarding process (KYC, VIES check, LEI check where applicable).

## AP-8 Approval limits and segregation of duties
Invoices may be processed straight-through only when they match PO and goods receipt within tolerance, pass all validation checks, have no risk alerts and are below EUR 25,000. All other invoices require a human approver with the appropriate approval limit. The person approving an invoice must not be the requester of the purchase order. No automated system may release payments.

## AP-9 Supplier communication
Communication with suppliers about invoice discrepancies must be factual, cite the PO number, invoice number and the specific discrepancy, and request a specific corrective document (credit note or corrected invoice). Drafts prepared by automated tools must be reviewed and sent by an AP clerk. Never include internal risk scores in supplier communication.

## AP-10 Extraction uncertainty
If key invoice fields (invoice number, date, total, VAT ID, IBAN, PO number) could not be read with sufficient confidence, an AP clerk must verify them against the original document before the invoice is processed further. Required action: route to manual data verification.
