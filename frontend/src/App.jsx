import { useState } from "react";
import { Toaster, toast } from "sonner";
import LoanForm from "./components/LoanForm";
import RiskGauge from "./components/RiskGauge";
import { predictLoanDefault } from "./api/predictClient";

/**
 * Root component. Owns the prediction request lifecycle as an explicit
 * status state machine (idle -> loading -> success | error) rather than
 * separate boolean flags, to avoid impossible/contradictory UI states.
 */
export default function App() {
  const [status, setStatus] = useState("idle");
  const [result, setResult] = useState(null);

  async function handleSubmitPrediction(applicationData) {
    setStatus("loading");
    setResult(null);

    const { data, error } = await predictLoanDefault(applicationData);

    if (error) {
      setStatus("error");
      toast.error(error);
      return;
    }

    setStatus("success");
    setResult(data);
  }

  return (
    <div className="max-w-[1100px] mx-auto px-6 py-8">
      <Toaster position="top-right" richColors />
      <header className="mb-8 border-b border-border pb-4">
        <h1 className="font-display font-semibold text-2xl tracking-tight text-ink">
          loan-risk-platform
        </h1>
        <p className="font-mono text-sm text-muted mt-2">
          Credit default risk, scored in real time.
        </p>
      </header>

      <main className="grid grid-cols-1 md:grid-cols-[1.3fr_1fr] gap-8 items-start">
        <LoanForm onSubmitPrediction={handleSubmitPrediction} isLoading={status === "loading"} />
        <RiskGauge
          status={status}
          probability={result?.default_probability ?? null}
          riskTier={result?.risk_tier ?? null}
        />
      </main>
    </div>
  );
}