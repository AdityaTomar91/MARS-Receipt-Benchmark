# Historical check of customer weighting · 30 December 2026

This is a separate dated follow-up after the first Online Retail experiment. It does not replace the original primary comparison. The direction of the discrepancy in that experiment is known. The Online Retail II records have not been retrieved or analysed before this commit. This GitHub note has no independent registration.

Use UCI Online Retail II (502, CC BY 4.0), first year only, invoice dates from 1 December 2009 to 30 November 2010 inclusive. Exclude every customer ID present anywhere in UCI Online Retail (352), including cancellations. Exclude unidentified customers and cancellations. Apply the same positive-line aggregation and reject ambiguous invoice identities as in PLAN-v7.md. Verify no customer or invoice overlap. The periods come from one retailer. Customer inactivity in the later period defines this cohort. This is a backward transport check, not a prospective deployment.

Keep the already fitted amount-band model and its original pilot sequence frozen. At the twelfth cutoff in the 10% sequence (zero-based rank 11 after the pilot entry), the limiting uniform-invoice policy in the original reference law, estimate the difference between uniform-customer selective risk and uniform-invoice selective risk. Use all eligible historical invoices. No refitting or recalibration.

The directional primary hypothesis for this check is that customer-weighted risk exceeds invoice-weighted risk. Compute a paired 95% percentile interval from 5,000 intact-customer resamples with NumPy default_rng(71161), recording undefined denominators. Call the direction supported only if the lower endpoint exceeds zero. Also report whether 10% falls between the two point estimates and the two coverages. An interval crossing zero, a shift that moves both risks to the same side, or a reversal will be reported. The original discovery remains exploratory.

Release only the program, instructions and summary counts or rates. No historical keys, individual predictions or numeric model cutoffs are released.
