import { z } from "zod";

/**
 * Mirrors api/schema.py's LoanApplication Pydantic model field-for-field.
 * Dual-validation strategy: backend is authoritative (never trust the
 * client); this schema exists purely for fast client-side UX feedback
 * before a network round-trip.
 *
 * Optional numeric fields transform "" -> undefined so an unfilled field
 * never reaches the API as a literal empty string (which would either
 * be rejected or silently mishandled by Pydantic's Optional[float]).
 */

const optionalNumber = (opts = {}) =>
  z
    .union([z.literal(""), z.coerce.number()])
    .optional()
    .transform((val) => (val === "" || val === undefined ? undefined : val))
    .refine((val) => val === undefined || opts.min === undefined || val >= opts.min, {
      message: opts.min !== undefined ? `Must be ≥ ${opts.min}` : undefined,
    })
    .refine((val) => val === undefined || opts.max === undefined || val <= opts.max, {
      message: opts.max !== undefined ? `Must be ≤ ${opts.max}` : undefined,
    });

const optionalString = () =>
  z.string().optional().transform((val) => (val === "" ? undefined : val));

export const loanApplicationSchema = z.object({
  // ---- Required (Option A: always visible) ----
  loan_amnt: z.coerce.number().positive("Must be greater than 0"),
  term: z.enum(["36 months", "60 months"], {
    errorMap: () => ({ message: "Select a loan term" }),
  }),
  sub_grade: z.string().regex(/^[A-G][1-5]$/, "Format: letter A-G + number 1-5, e.g. C3"),
  home_ownership: z.enum(["RENT", "OWN", "MORTGAGE", "OTHER", "NONE", "ANY"]),
  verification_status: z.enum(["Verified", "Source Verified", "Not Verified"]),
  purpose: z.string().min(1, "Select a purpose"),
  addr_state: z.string().length(2, "Use 2-letter state code").transform((v) => v.toUpperCase()),
  initial_list_status: z.enum(["w", "f"]),
  application_type: z.enum(["Individual", "Joint App"]),
  disbursement_method: z.enum(["Cash", "DirectPay"]),

  // ---- Optional (Option A: collapsible "advanced" section) ----
  int_rate: optionalNumber({ min: 0, max: 100 }),
  installment: optionalNumber({ min: 0 }),
  emp_length: optionalString(),
  annual_inc: optionalNumber({ min: 0 }),
  dti: optionalNumber({ min: 0 }),
  delinq_2yrs: optionalNumber({ min: 0 }),
  earliest_cr_line: optionalString(),
  fico_range_low: optionalNumber({ min: 300, max: 850 }),
  fico_range_high: optionalNumber({ min: 300, max: 850 }),
  inq_last_6mths: optionalNumber({ min: 0 }),
  mths_since_last_delinq: optionalNumber({ min: 0 }),
  mths_since_last_record: optionalNumber({ min: 0 }),
  open_acc: optionalNumber({ min: 0 }),
  pub_rec: optionalNumber({ min: 0 }),
  revol_bal: optionalNumber({ min: 0 }),
  revol_util: optionalNumber({ min: 0, max: 100 }),
  total_acc: optionalNumber({ min: 0 }),
  out_prncp: optionalNumber({ min: 0 }),
  out_prncp_inv: optionalNumber({ min: 0 }),
  total_pymnt: optionalNumber({ min: 0 }),
  total_pymnt_inv: optionalNumber({ min: 0 }),
  total_rec_prncp: optionalNumber({ min: 0 }),
  total_rec_int: optionalNumber({ min: 0 }),
  total_rec_late_fee: optionalNumber({ min: 0 }),
  recoveries: optionalNumber({ min: 0 }),
  collection_recovery_fee: optionalNumber({ min: 0 }),
  last_pymnt_amnt: optionalNumber({ min: 0 }),
  collections_12_mths_ex_med: optionalNumber({ min: 0 }),
  acc_now_delinq: optionalNumber({ min: 0 }),
  tot_coll_amt: optionalNumber({ min: 0 }),
  tot_cur_bal: optionalNumber({ min: 0 }),
  total_rev_hi_lim: optionalNumber({ min: 0 }),
});