import { useState } from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { loanApplicationSchema } from "../schema/loanApplicationSchema";
import { inputClass } from "./inputStyles";

/**
 * Core loan application form.
 *
 * Design decision (Option A - progressive disclosure): only the 10
 * required LoanApplication fields render by default. Optional fields
 * are collapsed under "Advanced" -- mirrors the model's own behavior,
 * since SimpleImputer handles missing optional fields via median/
 * most-frequent imputation, same as at training time.
 *
 * This component owns validation + submission-triggering only. It does
 * NOT call the API directly -- it hands clean data up to its parent,
 * which owns network/loading state (separation of concerns).
 */
export default function LoanForm({ onSubmitPrediction, isLoading }) {
  const [showAdvanced, setShowAdvanced] = useState(false);

  const {
    register,
    handleSubmit,
    formState: { errors },
  } = useForm({
    resolver: zodResolver(loanApplicationSchema),
    mode: "onBlur",
  });

  const onSubmit = (data) => onSubmitPrediction(data);

  return (
    <form
      onSubmit={handleSubmit(onSubmit)}
      noValidate
      className="bg-paper-raised border border-border rounded-lg p-6 shadow-card"
    >
      <fieldset className="mb-6">
        <legend className="font-display text-lg font-semibold mb-4 text-ink">Loan details</legend>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <Field label="Loan amount ($)" error={errors.loan_amnt}>
            <input type="number" step="0.01" className={inputClass} {...register("loan_amnt")} />
          </Field>

          <Field label="Term" error={errors.term}>
            <select className={inputClass} {...register("term")}>
              <option value="">Select term</option>
              <option value="36 months">36 months</option>
              <option value="60 months">60 months</option>
            </select>
          </Field>

          <Field label="Sub-grade (e.g. C3)" error={errors.sub_grade}>
            <input type="text" placeholder="C3" className={inputClass} {...register("sub_grade")} />
          </Field>

          <Field label="Home ownership" error={errors.home_ownership}>
            <select className={inputClass} {...register("home_ownership")}>
              <option value="">Select</option>
              {["RENT", "OWN", "MORTGAGE", "OTHER"].map((v) => (
                <option key={v} value={v}>{v}</option>
              ))}
            </select>
          </Field>

          <Field label="Verification status" error={errors.verification_status}>
            <select className={inputClass} {...register("verification_status")}>
              <option value="">Select</option>
              {["Verified", "Source Verified", "Not Verified"].map((v) => (
                <option key={v} value={v}>{v}</option>
              ))}
            </select>
          </Field>

          <Field label="Purpose" error={errors.purpose}>
            <input type="text" placeholder="debt_consolidation" className={inputClass} {...register("purpose")} />
          </Field>

          <Field label="State (e.g. CA)" error={errors.addr_state}>
            <input type="text" maxLength={2} placeholder="CA" className={inputClass} {...register("addr_state")} />
          </Field>

          <Field label="Initial list status" error={errors.initial_list_status}>
            <select className={inputClass} {...register("initial_list_status")}>
              <option value="">Select</option>
              <option value="w">w</option>
              <option value="f">f</option>
            </select>
          </Field>

          <Field label="Application type" error={errors.application_type}>
            <select className={inputClass} {...register("application_type")}>
              <option value="">Select</option>
              <option value="Individual">Individual</option>
              <option value="Joint App">Joint App</option>
            </select>
          </Field>

          <Field label="Disbursement method" error={errors.disbursement_method}>
            <select className={inputClass} {...register("disbursement_method")}>
              <option value="">Select</option>
              <option value="Cash">Cash</option>
              <option value="DirectPay">DirectPay</option>
            </select>
          </Field>
        </div>
      </fieldset>

      <button
        type="button"
        onClick={() => setShowAdvanced((prev) => !prev)}
        aria-expanded={showAdvanced}
        className="text-sm text-accent underline mb-6 bg-transparent border-none cursor-pointer p-0"
      >
        {showAdvanced ? "Hide" : "Show"} advanced fields (more accurate prediction)
      </button>

      {showAdvanced && (
        <fieldset className="mb-6 pt-4 border-t border-border">
          <legend className="font-display text-lg font-semibold mb-4 text-ink">Credit history (optional)</legend>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <Field label="Interest rate (%)" error={errors.int_rate}>
              <input type="number" step="0.01" className={inputClass} {...register("int_rate")} />
            </Field>
            <Field label="Installment ($)" error={errors.installment}>
              <input type="number" step="0.01" className={inputClass} {...register("installment")} />
            </Field>
            <Field label="Employment length" error={errors.emp_length}>
              <input type="text" placeholder="5 years" className={inputClass} {...register("emp_length")} />
            </Field>
            <Field label="Annual income ($)" error={errors.annual_inc}>
              <input type="number" step="0.01" className={inputClass} {...register("annual_inc")} />
            </Field>
            <Field label="DTI" error={errors.dti}>
              <input type="number" step="0.01" className={inputClass} {...register("dti")} />
            </Field>
            <Field label="Delinquencies (2yrs)" error={errors.delinq_2yrs}>
              <input type="number" className={inputClass} {...register("delinq_2yrs")} />
            </Field>
            <Field label="FICO low" error={errors.fico_range_low}>
              <input type="number" className={inputClass} {...register("fico_range_low")} />
            </Field>
            <Field label="FICO high" error={errors.fico_range_high}>
              <input type="number" className={inputClass} {...register("fico_range_high")} />
            </Field>
            <Field label="Inquiries (6mo)" error={errors.inq_last_6mths}>
              <input type="number" className={inputClass} {...register("inq_last_6mths")} />
            </Field>
            <Field label="Open accounts" error={errors.open_acc}>
              <input type="number" className={inputClass} {...register("open_acc")} />
            </Field>
            <Field label="Public records" error={errors.pub_rec}>
              <input type="number" className={inputClass} {...register("pub_rec")} />
            </Field>
            <Field label="Revolving balance ($)" error={errors.revol_bal}>
              <input type="number" step="0.01" className={inputClass} {...register("revol_bal")} />
            </Field>
            <Field label="Revolving utilization (%)" error={errors.revol_util}>
              <input type="number" step="0.01" className={inputClass} {...register("revol_util")} />
            </Field>
            <Field label="Total accounts" error={errors.total_acc}>
              <input type="number" className={inputClass} {...register("total_acc")} />
            </Field>
            <Field label="Total current balance ($)" error={errors.tot_cur_bal}>
              <input type="number" step="0.01" className={inputClass} {...register("tot_cur_bal")} />
            </Field>
            <Field label="Total revolving limit ($)" error={errors.total_rev_hi_lim}>
              <input type="number" step="0.01" className={inputClass} {...register("total_rev_hi_lim")} />
            </Field>
          </div>
        </fieldset>
      )}

      <button
        type="submit"
        disabled={isLoading}
        className="w-full py-3 px-4 bg-accent hover:bg-accent-hover disabled:opacity-60
                   disabled:cursor-not-allowed text-paper-raised font-semibold rounded-md
                   transition-colors"
      >
        {isLoading ? "Analyzing…" : "Predict"}
      </button>
    </form>
  );
}

function Field({ label, error, children }) {
  return (
    <label className="flex flex-col gap-1">
      <span className="text-sm font-medium text-muted">{label}</span>
      {children}
      {error && (
        <span className="text-xs text-risk-high" role="alert">
          {error.message}
        </span>
      )}
    </label>
  );
}