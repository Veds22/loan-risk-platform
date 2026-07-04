import { useAnimationControls, motion } from "framer-motion";
import { useEffect } from "react";

/**
 * Risk gauge — the app's signature visual element.
 *
 * Serves two purposes with one visual, rather than a separate spinner +
 * separate result chart:
 *   - status="loading": needle sweeps back and forth indeterminately
 *   - status="success": needle settles at the position corresponding to
 *     `probability`, colored by `riskTier`
 *   - status="idle"/"error": needle and center dot are NOT rendered at
 *     all (not rotated to a "zero" position) -- this deliberately avoids
 *     implying a false 0%-risk reading when no prediction has been made.
 *     Absence of data is represented as absence of the needle, not as
 *     a zero value.
 *
 * Coordinate systems used here (documented explicitly because this
 * component previously had three separate bugs from conflating them):
 *   1. SVG arc geometry (describeArc/polarToCartesian) uses standard
 *      math convention: 0deg = east, angles increase counterclockwise,
 *      y is flipped (subtracted) because SVG's y-axis points downward.
 *   2. CSS/Framer Motion `rotate` on the needle uses a COMPLETELY
 *      DIFFERENT convention: 0deg = north/up, angles increase clockwise.
 *      These two systems must never share the same angle formula.
 *   3. `transformOrigin` on an SVG line defaults to the element's own
 *      bounding box (fill-box), not the SVG canvas -- for a vertical
 *      line (zero-width bounding box) this silently produces the wrong
 *      pivot point. `transformBox: "view-box"` forces canvas coordinates.
 */

const RISK_COLORS = {
  low: "var(--color-risk-low, #3E7D5C)",
  medium: "var(--color-risk-medium, #B8863B)",
  high: "var(--color-risk-high, #A8433A)",
  idle: "var(--color-risk-idle, #8A8F98)",
};

const GAUGE_RADIUS = 80;
const GAUGE_CENTER = { x: 100, y: 100 };
const ARC_START_ANGLE = 180; // left end of the semicircle (arc's own coordinate system)
const ARC_END_ANGLE = 0; // right end of the semicircle

/**
 * @param {"idle"|"loading"|"success"|"error"} status
 * @param {number|null} probability - default_probability in [0,1]
 * @param {"low"|"medium"|"high"|null} riskTier
 */
export default function RiskGauge({ status, probability, riskTier }) {
  const controls = useAnimationControls();

  useEffect(() => {
    if (status === "loading") {
      // Needle-rotation convention: 0deg = up, so gauge-left = -90deg,
      // gauge-right = +90deg. Sweeps back and forth between the gauge's
      // own extremes -- deliberately not a full 360deg spin, since a
      // gauge needle spinning in circles reads as broken, not "working".
      controls.start({
        rotate: [-90, 90, -90],
        transition: { repeat: Infinity, duration: 1.4, ease: "easeInOut" },
      });
    } else if (status === "success" && probability !== null) {
      const needleRotation = -90 + probability * 180;
      controls.start({
        rotate: needleRotation,
        transition: { type: "spring", stiffness: 90, damping: 14 },
      });
    }
    // idle/error: no controls.start() call -- needle isn't rendered in
    // these states at all, so there is no rotation to set.
  }, [status, probability, controls]);

  const color = status === "success" && riskTier ? RISK_COLORS[riskTier] : RISK_COLORS.idle;
  const showNeedle = status === "loading" || status === "success";

  return (
    <div
      className="bg-paper-raised border border-border rounded-lg p-8 shadow-card
                 flex flex-col items-center gap-4 sticky top-8"
      role="img"
      aria-label={gaugeAriaLabel(status, probability, riskTier)}
    >
      <svg viewBox="0 0 200 120" width="220" height="132">
        {/* Background track — always visible, regardless of status */}
        <path
          d={describeArc(GAUGE_CENTER, GAUGE_RADIUS, ARC_START_ANGLE, ARC_END_ANGLE)}
          fill="none"
          stroke="#E4E1D8"
          strokeWidth="10"
          strokeLinecap="round"
        />

        {/* Colored progress arc — only drawn once we have an actual result */}
        {status === "success" && probability !== null && (
          <motion.path
            d={describeArc(GAUGE_CENTER, GAUGE_RADIUS, ARC_START_ANGLE, ARC_END_ANGLE)}
            fill="none"
            stroke={color}
            strokeWidth="10"
            strokeLinecap="round"
            strokeDasharray={Math.PI * GAUGE_RADIUS}
            initial={{ strokeDashoffset: Math.PI * GAUGE_RADIUS }}
            animate={{ strokeDashoffset: Math.PI * GAUGE_RADIUS * (1 - probability) }}
            transition={{ duration: 0.8, ease: "easeOut" }}
          />
        )}

        {/* Needle + center dot — conditionally rendered, see status docs above */}
        {showNeedle && (
          <>
            <motion.line
              x1={GAUGE_CENTER.x}
              y1={GAUGE_CENTER.y}
              x2={GAUGE_CENTER.x}
              y2={GAUGE_CENTER.y - GAUGE_RADIUS + 15}
              stroke={color}
              strokeWidth="3"
              strokeLinecap="round"
              style={{
                transformOrigin: `${GAUGE_CENTER.x}px ${GAUGE_CENTER.y}px`,
                transformBox: "view-box",
              }}
              animate={controls}
            />
            <circle cx={GAUGE_CENTER.x} cy={GAUGE_CENTER.y} r="5" fill={color} />
          </>
        )}
      </svg>

      <div className="flex flex-col items-center gap-1 text-center">
        {status === "loading" && (
          <span className="font-mono text-sm text-muted">Analyzing…</span>
        )}
        {status === "success" && probability !== null && (
          <>
            <span className="font-mono text-2xl font-medium" style={{ color }}>
              {(probability * 100).toFixed(1)}%
            </span>
            <span className="text-sm font-semibold uppercase tracking-wide" style={{ color }}>
              {riskTier} risk
            </span>
          </>
        )}
        {status === "idle" && (
          <span className="font-mono text-sm text-muted">
            Submit an application to see a prediction
          </span>
        )}
        {status === "error" && (
          <span className="font-mono text-sm text-risk-high">Prediction unavailable</span>
        )}
      </div>
    </div>
  );
}

/**
 * Builds an SVG arc path between two angles on the gauge's own angle
 * convention (180deg = left, 0deg = right, sweeping through the top).
 * Pure geometry helper -- no component state or side effects.
 */
function describeArc(center, radius, startAngleDeg, endAngleDeg) {
  const start = polarToCartesian(center, radius, startAngleDeg);
  const end = polarToCartesian(center, radius, endAngleDeg);
  return `M ${start.x} ${start.y} A ${radius} ${radius} 0 0 1 ${end.x} ${end.y}`;
}

/**
 * Standard polar-to-cartesian conversion, with y flipped to account for
 * SVG's downward-increasing y-axis. Uses the arc's own angle convention
 * (0deg = east/right, increasing counterclockwise) -- NOT the same
 * convention as the needle's CSS rotation, which is a different system
 * entirely (see file header comment).
 */
function polarToCartesian(center, radius, angleDeg) {
  const angleRad = (angleDeg * Math.PI) / 180;
  return {
    x: center.x + radius * Math.cos(angleRad),
    y: center.y - radius * Math.sin(angleRad),
  };
}

function gaugeAriaLabel(status, probability, riskTier) {
  if (status === "loading") return "Analyzing loan application";
  if (status === "success") {
    return `Default probability ${(probability * 100).toFixed(1)}%, ${riskTier} risk`;
  }
  if (status === "error") return "Prediction failed";
  return "Awaiting loan application";
}