import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  Legend,
  LinearScale,
  Tooltip,
} from 'chart.js'
import { Bar } from 'react-chartjs-2'
import Card from '../components/Card'
import Badge from '../components/Badge'
import Button from '../components/Button'
import Header from '../components/Header'
import { DEMO_MACHINE } from '../components/DemoGuide'
import { axisDefaults, tooltipDefaults, PALETTE } from '../components/charts/palette'
import { apiPost } from '../api/client'
import { useApi } from '../api/hooks'
import { useI18n, type TranslationKey } from '../i18n'
import type { DecisionResolveResult, DecisionScenario, MachineTimeline, PendingDecision } from '../api/types'

ChartJS.register(CategoryScale, LinearScale, BarElement, Tooltip, Legend)

// ---------------------------------------------------------------------------
// RBAC — role hierarchy and scenario → minimum-role matrix.
// Must mirror the backend enforcement in src/api/routers/decisions.py.
// ---------------------------------------------------------------------------
export type HumanRole = 'SUPERVISOR' | 'PRODUCTION_MANAGER' | 'PLANT_MANAGER'

const ROLE_RANK: Record<HumanRole, number> = {
  SUPERVISOR: 1,
  PRODUCTION_MANAGER: 2,
  PLANT_MANAGER: 3,
}

const SCENARIO_MIN_ROLE: Record<string, HumanRole> = {
  OBSERVE: 'SUPERVISOR',
  DISPATCH_TECHNICIAN: 'SUPERVISOR',
  PLANNED: 'SUPERVISOR',
  REDUCE_LOAD: 'PRODUCTION_MANAGER',
  SHUTDOWN: 'PLANT_MANAGER',
}

// Demo credentials — these are presentation-only PINs, NOT production secrets.
const DEMO_ROLE_PINS: Record<HumanRole, string | null> = {
  SUPERVISOR: null, // base role; no PIN needed
  PRODUCTION_MANAGER: '4827',
  PLANT_MANAGER: '7391',
}

const ROLE_IDENTITY: Record<HumanRole, string> = {
  SUPERVISOR: 'HUMAN-SUP-1',
  PRODUCTION_MANAGER: 'HUMAN-PMGR-1',
  PLANT_MANAGER: 'HUMAN-PLANT-1',
}

const BASE_ROLE: HumanRole = 'SUPERVISOR'

function canExecute(userRole: HumanRole, scenario: string): boolean {
  const minRole = SCENARIO_MIN_ROLE[scenario] ?? 'PLANT_MANAGER'
  return ROLE_RANK[userRole] >= ROLE_RANK[minRole]
}

// ISA-101 scenario bar colours — mirrors palette.ts, SHUTDOWN stays red
const SCENARIO_COLOR: Record<string, string> = {
  OBSERVE: PALETTE.OBSERVE,
  DISPATCH_TECHNICIAN: PALETTE.DISPATCH_TECHNICIAN,
  PLANNED: PALETTE.PLANNED,
  REDUCE_LOAD: PALETTE.REDUCE_LOAD,
  SHUTDOWN: PALETTE.SHUTDOWN,
}

// ---------------------------------------------------------------------------
// Sub-components
// ---------------------------------------------------------------------------

function ScenarioCostChart({
  scenarios,
  legendDirect,
  legendRiskAdj,
  ariaLabel,
}: {
  scenarios: DecisionScenario[]
  legendDirect: string
  legendRiskAdj: string
  ariaLabel: string
}) {
  if (scenarios.length === 0) return null

  // Build labels — recommended scenario gets a ✓ marker (non-colour identifier)
  const labels = scenarios.map((s) =>
    s.is_recommended ? `✓ ${s.scenario.replace(/_/g, ' ')}` : s.scenario.replace(/_/g, ' '),
  )

  const directValues = scenarios.map((s) => s.cost)
  const riskValues = scenarios.map((s) => s.expected_cost ?? s.cost)

  // Per-bar colours from palette for direct cost; risk-adj bars at 50% opacity
  const directColors = scenarios.map((s) => SCENARIO_COLOR[s.scenario] ?? PALETTE.NEUTRAL)
  const riskColors = scenarios.map((s) => {
    const base = SCENARIO_COLOR[s.scenario] ?? PALETTE.NEUTRAL
    return base + '80' // 50% opacity via hex alpha
  })

  // Recommended scenario gets a yellow outline border on both bar groups
  const borderColors = scenarios.map((s) => (s.is_recommended ? PALETTE.ALARM_P3 : 'transparent'))
  const borderWidths = scenarios.map((s) => (s.is_recommended ? 2 : 0))

  const data = {
    labels,
    datasets: [
      {
        label: legendDirect,
        data: directValues,
        backgroundColor: directColors,
        borderColor: borderColors,
        borderWidth: borderWidths,
        borderRadius: 3,
      },
      {
        label: legendRiskAdj,
        data: riskValues,
        backgroundColor: riskColors,
        borderColor: borderColors,
        borderWidth: borderWidths,
        borderRadius: 3,
      },
    ],
  }

  function fmtEur(n: number): string {
    return `€${n.toLocaleString(undefined, { maximumFractionDigits: 0 })}`
  }

  // Scale height with number of scenarios so bars are legible
  const chartHeight = Math.max(160, scenarios.length * 44)

  return (
    <div style={{ height: chartHeight }} aria-label={ariaLabel}>
      <Bar
        data={data}
        options={{
          indexAxis: 'y' as const,
          responsive: true,
          maintainAspectRatio: false,
          animation: false,
          plugins: {
            legend: {
              display: true,
              position: 'top' as const,
              labels: {
                color: PALETTE.TICK,
                font: { family: "'IBM Plex Mono', monospace", size: 9 },
                boxWidth: 10,
                padding: 8,
              },
            },
            tooltip: {
              ...tooltipDefaults,
              callbacks: {
                label: (ctx) => {
                  const val = ctx.parsed.x
                  return ` ${ctx.dataset.label}: ${val != null ? fmtEur(val) : '—'}`
                },
              },
            },
          },
          scales: {
            x: {
              ...axisDefaults,
              ticks: {
                ...axisDefaults.ticks,
                maxTicksLimit: 5,
                callback: (v) => (typeof v === 'number' ? fmtEur(v) : String(v)),
              },
            },
            y: {
              ...axisDefaults,
              ticks: {
                ...axisDefaults.ticks,
                maxRotation: 0,
              },
            },
          },
        }}
      />
    </div>
  )
}

function WatchdogRing({ remainingSeconds, totalSeconds }: { remainingSeconds: number; totalSeconds: number }) {
  const { t } = useI18n()
  const r = 40
  const circ = 2 * Math.PI * r
  const pct = totalSeconds > 0 ? Math.max(remainingSeconds, 0) / totalSeconds : 0
  const dashOffset = circ * (1 - pct)
  const color = pct < 0.2 ? '#ff1744' : pct < 0.5 ? '#ffd600' : '#448aff'
  const minutes = Math.floor(Math.max(remainingSeconds, 0) / 60)
  const seconds = Math.max(remainingSeconds, 0) % 60

  return (
    <div className="flex items-center gap-3">
      <svg width="100" height="100" viewBox="0 0 100 100" className="shrink-0">
        <circle cx="50" cy="50" r={r} fill="none" stroke="rgba(255,255,255,0.06)" strokeWidth="8" />
        <circle
          cx="50"
          cy="50"
          r={r}
          fill="none"
          stroke={color}
          strokeWidth="8"
          strokeDasharray={circ}
          strokeDashoffset={dashOffset}
          strokeLinecap="round"
          transform="rotate(-90, 50, 50)"
        />
        <text x="50" y="46" textAnchor="middle" fill="#f7f8f8" fontSize="13" fontWeight="600" fontFamily="'IBM Plex Mono', monospace">
          {minutes}:{seconds.toString().padStart(2, '0')}
        </text>
        <text x="50" y="60" textAnchor="middle" fill="#6b6b73" fontSize="9" fontFamily="'IBM Plex Sans', sans-serif">
          min:sec
        </text>
      </svg>
      <div className="flex flex-col">
        <span className="text-xs text-text-primary font-medium">{t('decision.autoApproveTimer')}</span>
        <span className="text-[11px] text-text-tertiary">{t('decision.autoApproveAtZero')}</span>
      </div>
    </div>
  )
}

function SensorBar({ label, value, max, color }: { label: string; value: number; max: number; color: string }) {
  const pct = max > 0 ? (value / max) * 100 : 0
  return (
    <div className="flex items-center gap-2">
      <span className="w-36 text-xs text-text-secondary truncate shrink-0">{label}</span>
      <div className="flex-1 h-3 bg-bg-secondary rounded-sm overflow-hidden border border-border-subtle">
        <div
          className="h-full rounded-sm transition-all duration-500"
          style={{ width: `${Math.min(pct, 100)}%`, backgroundColor: color, opacity: 0.8 }}
        />
      </div>
      <span className="w-12 text-xs text-right font-mono text-text-secondary">{(value * 100).toFixed(0)}%</span>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Escalation position indicator
// Shows the current OBSERVE streak out of the 2-step limit, and the next step.
// ---------------------------------------------------------------------------
const OBSERVE_LIMIT = 2

function computeObserveStreak(events: MachineTimeline['events']): number {
  let streak = 0
  for (const ev of events) {
    if (ev.recommendation === 'OBSERVE') {
      streak++
    } else {
      break
    }
  }
  return streak
}

function isIdentifiedFault(faultType: string | null | undefined): boolean {
  if (!faultType) return false
  const upper = faultType.toUpperCase()
  return upper !== 'UNCLASSIFIED_ANOMALY' && upper !== 'UNKNOWN'
}

interface ObserveStreakIndicatorProps {
  aiRecommendation: string | null
  faultType: string | null | undefined
  timeline: MachineTimeline | null
}

function ObserveStreakIndicator({ aiRecommendation, faultType, timeline }: ObserveStreakIndicatorProps) {
  const { t } = useI18n()

  // Only render when the current recommendation is OBSERVE or we have streak data showing OBSERVE history
  if (!aiRecommendation) return null

  const events = timeline?.events ?? []
  const streak = computeObserveStreak(events)
  const identified = isIdentifiedFault(faultType)
  const nextLabel = identified ? t('decision.nextStepPlanned') : t('decision.nextStepDispatch')

  if (aiRecommendation !== 'OBSERVE') {
    // Already escalated — show what step was reached
    return (
      <div className="flex items-center gap-2 px-3 py-1.5 rounded-md bg-alarm-p3/10 border border-alarm-p3/30 text-alarm-p3 text-[11px] font-medium">
        <span aria-hidden="true">▲</span>
        <span>{t('decision.escalatedTo', { next: t(`scenario.label.${aiRecommendation}` as Parameters<typeof t>[0]) })}</span>
      </div>
    )
  }

  return (
    <div className="flex items-center gap-2 px-3 py-1.5 rounded-md bg-alarm-p3/10 border border-alarm-p3/30 text-[11px]">
      <span aria-hidden="true" className="text-alarm-p3 font-bold">▲</span>
      <span className="text-text-secondary font-medium">
        {t('decision.observeStreak', { streak, limit: OBSERVE_LIMIT, next: nextLabel })}
      </span>
      {/* Pip indicators: filled = consumed watch, empty = remaining */}
      <div className="flex items-center gap-1 ml-1" aria-hidden="true">
        {Array.from({ length: OBSERVE_LIMIT }, (_, i) => (
          <span
            key={i}
            className={`inline-block w-2 h-2 rounded-sm ${i < streak ? 'bg-alarm-p3' : 'bg-alarm-p3/25 border border-alarm-p3/40'}`}
          />
        ))}
      </div>
    </div>
  )
}

function useCountdown(dueAt: string | null): number {
  const [remaining, setRemaining] = useState(0)
  useEffect(() => {
    if (!dueAt) return
    const update = () => setRemaining(Math.floor((new Date(dueAt).getTime() - Date.now()) / 1000))
    update()
    const interval = setInterval(update, 1000)
    return () => clearInterval(interval)
  }, [dueAt])
  return remaining
}

// ---------------------------------------------------------------------------
// PIN elevation modal
// ---------------------------------------------------------------------------
interface PinModalProps {
  targetRole: HumanRole
  onSuccess: (role: HumanRole) => void
  onCancel: () => void
}

function PinModal({ targetRole, onSuccess, onCancel }: PinModalProps) {
  const { t } = useI18n()
  const [pin, setPin] = useState('')
  const [error, setError] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    inputRef.current?.focus()
  }, [])

  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onCancel()
    }
    document.addEventListener('keydown', handler)
    return () => document.removeEventListener('keydown', handler)
  }, [onCancel])

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (pin === DEMO_ROLE_PINS[targetRole]) {
      setError(false)
      onSuccess(targetRole)
    } else {
      setError(true)
      setPin('')
      inputRef.current?.focus()
    }
  }

  const roleKey = `rbac.role.${targetRole}` as TranslationKey

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="pin-modal-title"
    >
      <div className="bg-bg-elevated border border-border-default rounded-xl shadow-2xl w-full max-w-sm mx-4 p-6">
        <h2 id="pin-modal-title" className="text-base font-semibold text-text-primary mb-1">
          {t('rbac.modal.title')}
        </h2>
        <p className="text-[12px] text-text-secondary mb-4">
          {t('rbac.modal.body', { role: t(roleKey) })}
        </p>

        <form onSubmit={handleSubmit} className="flex flex-col gap-3">
          <input
            ref={inputRef}
            type="password"
            inputMode="numeric"
            autoComplete="off"
            value={pin}
            onChange={(e) => { setPin(e.target.value); setError(false) }}
            placeholder={t('rbac.modal.pinPlaceholder')}
            className={`w-full rounded-lg border px-4 py-2 text-sm font-mono bg-bg-secondary text-text-primary placeholder:text-text-tertiary outline-none focus:ring-2 focus:ring-alarm-p0 ${
              error ? 'border-alarm-p4' : 'border-border-default'
            }`}
            aria-label={t('rbac.modal.pinPlaceholder')}
          />
          {error && (
            <p className="text-[11px] text-alarm-p4">{t('rbac.modal.wrongPin')}</p>
          )}
          <div className="flex gap-2 justify-end mt-1">
            <Button variant="ghost" size="sm" onClick={onCancel} type="button">
              {t('rbac.modal.cancel')}
            </Button>
            <Button variant="primary" size="sm" type="submit" disabled={pin.length === 0}>
              {t('rbac.modal.confirm')}
            </Button>
          </div>
        </form>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Main screen
// ---------------------------------------------------------------------------
export default function DecisionScreen() {
  const { t } = useI18n()
  const pendingApi = useApi<PendingDecision[]>('/decisions/pending', 10000)
  const [selectedScenario, setSelectedScenario] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [result, setResult] = useState<DecisionResolveResult | null>(null)
  const [submitError, setSubmitError] = useState<string | null>(null)

  // Session identity — starts as base SUPERVISOR
  const [sessionRole, setSessionRole] = useState<HumanRole>(BASE_ROLE)

  // PIN modal state: the role we are trying to elevate to (null = closed)
  const [elevatingTo, setElevatingTo] = useState<HumanRole | null>(null)
  // After elevation, which scenario to immediately execute
  const [pendingScenario, setPendingScenario] = useState<string | null>(null)

  const decision = pendingApi.data?.[0] ?? null
  const remainingSeconds = useCountdown(decision?.due_at ?? null)

  // Timeline for the current pending decision's machine — drives the escalation indicator.
  // When there is no decision, machine_id is '' which results in a 404; the error is
  // swallowed silently and machineTimeline stays null — safe for the empty-state branch.
  const timelineApi = useApi<MachineTimeline>(
    decision ? `/machines/${decision.machine_id}/timeline` : '',
  )
  const machineTimeline = timelineApi.data

  // SHAP values → top sensor contribution bars (normalized to the max |value|).
  const shapEntries = decision?.shap_values
    ? Object.entries(decision.shap_values)
        .map(([key, value]) => ({ label: key.replace(/_value$/, '').replace(/_/g, ' '), value: Math.abs(value) }))
        .sort((a, b) => b.value - a.value)
        .slice(0, 6)
    : []
  const shapMax = shapEntries[0]?.value ?? 1
  const palette = ['#ff1744', '#ff8c00', '#ffd600', '#448aff', '#448aff', '#448aff']
  const sensorContributions = shapEntries.map((e, i) => ({
    ...e,
    normalized: shapMax > 0 ? e.value / shapMax : 0,
    color: palette[i],
  }))

  const recommended = decision?.scenarios.find((s) => s.is_recommended) ?? null
  const totalSeconds =
    decision?.due_at && decision.created_at
      ? Math.max(
          Math.floor((new Date(decision.due_at).getTime() - new Date(decision.created_at).getTime()) / 1000),
          1,
        )
      : 180

  const executeScenario = async (scenarioId: string, role: HumanRole) => {
    if (!decision) return
    setSubmitting(true)
    setSubmitError(null)
    try {
      const response = await apiPost<DecisionResolveResult>(`/decisions/${decision.id}/resolve`, {
        scenario_id: scenarioId,
        operator_role: role,
        operator_id: ROLE_IDENTITY[role],
      })
      setResult(response)
      setSelectedScenario(null)
      pendingApi.refetch()
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : String(err))
    } finally {
      setSubmitting(false)
    }
  }

  const handleExecute = async () => {
    if (!decision || !selectedScenario) return

    if (!canExecute(sessionRole, selectedScenario)) {
      // Determine the minimum role required and open the PIN modal
      const minRole = SCENARIO_MIN_ROLE[selectedScenario] ?? 'PLANT_MANAGER'
      setPendingScenario(selectedScenario)
      setElevatingTo(minRole)
      return
    }

    await executeScenario(selectedScenario, sessionRole)
  }

  const handlePinSuccess = async (newRole: HumanRole) => {
    setElevatingTo(null)
    setSessionRole(newRole)
    if (pendingScenario) {
      const scenario = pendingScenario
      setPendingScenario(null)
      await executeScenario(scenario, newRole)
    }
  }

  const handlePinCancel = () => {
    setElevatingTo(null)
    setPendingScenario(null)
  }

  const handleReturnToBase = () => {
    setSessionRole(BASE_ROLE)
  }

  const roleDisplayKey = `rbac.role.${sessionRole}` as TranslationKey

  if (pendingApi.error && !decision) {
    return (
      <div className="p-4">
        <Header title={t('decision.title')} />
        <Card>
          <p className="text-alarm-p4 text-sm">
            {t('decision.backendUnreachable')} {pendingApi.error}
          </p>
        </Card>
      </div>
    )
  }

  if (!decision) {
    return (
      <div className="p-4">
        <Header title={t('decision.title')} />
        {result && (
          <Card className="mb-3 border-success/50">
            <p className="text-success text-sm font-medium">
              ✓ {t('decision.executed')} {result.chosen_scenario_id}
              {result.overridden && ` ${t('decision.overriddenNote')}`}
              {result.work_order_id && ` · ${t('decision.workOrder')} ${result.work_order_id}`}
            </p>
          </Card>
        )}
        <Card>
          <p className="text-text-secondary text-sm">{t('decision.noPending')}</p>
          <p className="text-text-tertiary text-xs mt-1">{t('decision.noPendingHint')}</p>
          <Link
            to={`/machines/${DEMO_MACHINE}#demo-controls`}
            className="inline-block mt-3 rounded-md bg-info px-3 py-1.5 text-[13px] font-semibold text-white no-underline hover:opacity-90"
          >
            {t('decision.tryIt')}
          </Link>
        </Card>
      </div>
    )
  }

  const scenarioGridClass =
    decision.scenarios.length >= 5 ? 'grid grid-cols-5 gap-3' : 'grid grid-cols-4 gap-3'

  return (
    <div className="p-4">
      {/* PIN elevation modal — rendered above everything */}
      {elevatingTo && (
        <PinModal
          targetRole={elevatingTo}
          onSuccess={handlePinSuccess}
          onCancel={handlePinCancel}
        />
      )}

      <Header title={t('decision.title')} />

      {/* Human-oversight transparency note (EU AI Act) */}
      <Card className="mb-3">
        <p className="text-[11px] text-text-tertiary leading-relaxed">
          <span className="text-text-secondary font-medium">{t('decision.oversightTitle')}</span>{' '}
          {t('decision.oversightBody')}
        </p>
      </Card>

      {/* Current session identity badge */}
      <Card className="mb-3">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <div className="flex items-center gap-2">
            <span className="text-xs text-text-secondary">{t('rbac.sessionLabel')}</span>
            <span className="font-mono text-xs text-text-primary">{ROLE_IDENTITY[sessionRole]}</span>
            <Badge
              variant={sessionRole === 'PLANT_MANAGER' ? 'p4' : sessionRole === 'PRODUCTION_MANAGER' ? 'p3' : 'p0'}
              label={t(roleDisplayKey)}
            />
          </div>
          {sessionRole !== BASE_ROLE && (
            <button
              onClick={handleReturnToBase}
              className="text-[11px] text-text-tertiary hover:text-text-secondary underline"
            >
              {t('rbac.returnToBase')}
            </button>
          )}
        </div>
      </Card>

      {/* Active Alarm Banner — tier aligned to AI recommendation (ISA-101) */}
      {(() => {
        // Align banner tier to the recommended scenario, not raw severity
        const rec = decision.ai_recommendation ?? ''
        const isShutdownOrReduce = rec === 'SHUTDOWN' || rec === 'REDUCE_LOAD'
        const isObserveOrDispatch = rec === 'OBSERVE' || rec === 'DISPATCH_TECHNICIAN'
        const tierColor = isShutdownOrReduce
          ? 'text-alarm-p4'
          : isObserveOrDispatch
            ? 'text-alarm-p3'
            : 'text-[#fb923c]'  // PLANNED → action/orange
        const tierBorder = isShutdownOrReduce
          ? 'border-alarm-p4/50'
          : isObserveOrDispatch
            ? 'border-alarm-p3/50'
            : 'border-[#fb923c]/50'
        const tierBg = isShutdownOrReduce
          ? 'bg-alarm-p4/20 border-alarm-p4/40'
          : isObserveOrDispatch
            ? 'bg-alarm-p3/20 border-alarm-p3/40'
            : 'bg-[#fb923c]/20 border-[#fb923c]/40'
        const tierShape = isShutdownOrReduce ? '■' : isObserveOrDispatch ? '▲' : '◆'
        const tierBadgeVariant: 'p4' | 'p3' | 'warning' = isShutdownOrReduce ? 'p4' : isObserveOrDispatch ? 'p3' : 'warning'
        const tierLabel = isShutdownOrReduce
          ? t('status.critical')
          : isObserveOrDispatch
            ? t('status.watch')
            : t('status.action')

        return (
          <Card className={`mb-3 ${tierBorder}`}>
            <div className="flex items-start gap-3 min-h-14">
              <div className={`w-10 h-10 rounded-full ${tierBg} border flex items-center justify-center shrink-0 mt-0.5`}>
                <span className={`${tierColor} font-bold text-lg`} aria-hidden="true">{tierShape}</span>
              </div>
              <div className="flex-1 min-w-0">
                {/* Machine ID prominently */}
                <p className="text-text-secondary text-xs mb-0.5">
                  {t('decision.machine')}{' '}
                  <Link
                    to={`/machines/${decision.machine_id}`}
                    className="text-alarm-p0 font-semibold text-sm hover:underline"
                  >
                    {decision.machine_id} ↗
                  </Link>
                </p>
                <div className="flex items-center gap-2 flex-wrap">
                  {/* Tier shape + label + fault */}
                  <span className={`${tierColor} text-sm font-semibold flex items-center gap-1`}>
                    <span aria-hidden="true">{tierShape}</span>
                    <span>{tierLabel}</span>
                    {decision.fault_type && (
                      <span className="text-text-secondary font-normal">
                        {' '}— {decision.fault_type.replace(/_/g, ' ')}
                      </span>
                    )}
                  </span>
                  <Badge variant={tierBadgeVariant} label={t('decision.pending')} />
                </div>
                <p className="text-text-tertiary text-[11px] mt-0.5">
                  {decision.rul_hours != null && `RUL: ${decision.rul_hours.toFixed(0)} h`}
                  {decision.anomaly_score != null && ` · ${t('decision.anomalyScore')}: ${decision.anomaly_score.toFixed(2)}`}
                </p>
              </div>
              {decision.ai_recommendation && (
                <div className="flex flex-col items-end gap-1 shrink-0">
                  <span className="text-[11px] text-text-tertiary">{t('decision.aiRecommends')}</span>
                  <Badge
                    variant={tierBadgeVariant}
                    label={t(`scenario.${decision.ai_recommendation}` as TranslationKey)}
                  />
                </div>
              )}
            </div>
            {/* Escalation position indicator — only meaningful for OBSERVE recommendations */}
            <div className="mt-2">
              <ObserveStreakIndicator
                aiRecommendation={decision.ai_recommendation}
                faultType={decision.fault_type}
                timeline={machineTimeline}
              />
            </div>
          </Card>
        )
      })()}

      {submitError && (
        <Card className="mb-3 border-alarm-p4/50">
          <p className="text-alarm-p4 text-xs">
            {t('decision.executionFailed')} {submitError}
          </p>
        </Card>
      )}

      <div className="grid grid-cols-5 gap-3">
        {/* Sensor Contribution Bars */}
        <div className="col-span-3">
          <Card title={t('decision.sensorContribution')} subtitle={t('decision.sensorContributionSub')}>
            {sensorContributions.length === 0 ? (
              <p className="text-text-tertiary text-xs py-4">{t('decision.noShap')}</p>
            ) : (
              <div className="flex flex-col gap-2">
                {sensorContributions.map((s) => (
                  <SensorBar key={s.label} label={s.label} value={s.normalized} max={1} color={s.color} />
                ))}
              </div>
            )}
          </Card>
        </div>

        {/* Watchdog Timer */}
        <div className="col-span-2">
          <Card title={t('decision.responseTimer')}>
            <div className="flex items-center justify-center">
              <WatchdogRing remainingSeconds={remainingSeconds} totalSeconds={totalSeconds} />
            </div>
            <p className="text-[11px] text-text-tertiary text-center mt-2">
              {t('decision.pendingSince')} {new Date(decision.created_at).toLocaleTimeString()}
            </p>
          </Card>
        </div>
      </div>

      {/* Scenario Cost Comparison Chart */}
      {decision.scenarios.length > 0 && (
        <Card
          title={t('decision.costComparison')}
          subtitle={t('decision.costComparisonSub')}
          className="mt-3"
        >
          <ScenarioCostChart
            scenarios={decision.scenarios}
            legendDirect={t('decision.legendDirect')}
            legendRiskAdj={t('decision.legendRiskAdj')}
            ariaLabel={t('decision.costChartAriaLabel')}
          />
        </Card>
      )}

      {/* Decision Options */}
      <Card title={t('decision.options')} subtitle={t('decision.optionsSub')} className="mt-3">
        <div className={scenarioGridClass}>
          {decision.scenarios.map((opt) => {
            const descriptionKey = `scenario.${opt.scenario}` as TranslationKey
            const isRecommended = opt.scenario === recommended?.scenario
            const isSelected = selectedScenario === opt.scenario
            const locked = !canExecute(sessionRole, opt.scenario)
            const minRoleKey = `rbac.role.${SCENARIO_MIN_ROLE[opt.scenario] ?? 'PLANT_MANAGER'}` as TranslationKey

            const scenarioLabelKey = `scenario.label.${opt.scenario}` as TranslationKey
            return (
              <button
                key={opt.scenario}
                onClick={() => setSelectedScenario(opt.scenario)}
                className={`flex flex-col gap-2 p-4 rounded-lg border transition-all duration-150 text-left min-h-14 ${
                  isSelected
                    ? 'border-alarm-p0 bg-alarm-p0/10'
                    : isRecommended
                      ? 'border-alarm-p3/50 bg-alarm-p3/5'
                      : locked
                        ? 'border-border-subtle bg-bg-secondary opacity-70'
                        : 'border-border-default bg-bg-elevated hover:bg-bg-hover'
                } ${opt.scenario === 'SHUTDOWN' ? 'border-alarm-p4/30 hover:border-alarm-p4/60' : ''}`}
              >
                <div className="flex items-center justify-between">
                  <span
                    className={`text-sm font-semibold ${
                      opt.scenario === 'SHUTDOWN' ? 'text-alarm-p4' : 'text-text-primary'
                    }`}
                  >
                    {t(scenarioLabelKey)}
                  </span>
                  {isRecommended && <Badge variant="warning" label={t('decision.recommended')} />}
                </div>

                <p className="text-[11px] text-text-secondary leading-tight">{t(descriptionKey)}</p>
                {opt.scenario === 'REDUCE_LOAD' && opt.load_reduction_percent != null && (
                  <p className="text-[11px] text-alarm-p0 leading-tight font-medium">
                    {t('decision.loadBridge', {
                      pct: opt.load_reduction_percent,
                      p: Math.min(99, Math.round((opt.survival_to_repair ?? 0) * 100)),
                    })}
                  </p>
                )}

                <div className="grid grid-cols-2 gap-2 mt-1">
                  <div className="flex flex-col">
                    <span className="text-[10px] text-text-tertiary uppercase">{t('decision.directCost')}</span>
                    <span className="text-xs font-mono text-text-primary">
                      €{opt.cost.toLocaleString(undefined, { maximumFractionDigits: 0 })}
                    </span>
                  </div>
                  <div className="flex flex-col">
                    <span className="text-[10px] text-text-tertiary uppercase" title={t('decision.riskAdjTooltip')}>
                      {t('decision.riskAdj')}
                    </span>
                    <span className="text-xs font-mono text-text-secondary">
                      €{(opt.expected_cost ?? 0).toLocaleString(undefined, { maximumFractionDigits: 0 })}
                    </span>
                  </div>
                </div>

                {/* Required role badge */}
                <div className="flex items-center gap-1 mt-1">
                  {locked ? (
                    <span className="text-[10px] text-alarm-p3">🔒 {t(minRoleKey)}</span>
                  ) : (
                    <span className="text-[10px] text-text-tertiary">✓ {t(minRoleKey)}</span>
                  )}
                </div>
              </button>
            )
          })}
        </div>
        {decision.scenarios.length === 0 && (
          <p className="text-text-tertiary text-xs py-4">{t('decision.scenariosPending')}</p>
        )}
      </Card>

      {/* Execute Button */}
      {selectedScenario && (
        <div className="flex flex-col items-end gap-2 mt-3">
          {!canExecute(sessionRole, selectedScenario) && (
            <p className="text-[12px] text-alarm-p3">
              {t('rbac.insufficientRole', {
                role: t(`rbac.role.${SCENARIO_MIN_ROLE[selectedScenario] ?? 'PLANT_MANAGER'}` as TranslationKey),
              })}
            </p>
          )}
          <Button
            variant={selectedScenario === 'SHUTDOWN' ? 'alarm' : 'primary'}
            size="lg"
            className="min-h-14 px-8 font-semibold"
            onClick={handleExecute}
            disabled={submitting}
          >
            {submitting
              ? t('decision.executing')
              : canExecute(sessionRole, selectedScenario)
                ? `${t('decision.execute')} ${t(`scenario.label.${selectedScenario}` as TranslationKey)}`
                : `🔒 ${t('rbac.elevateAndExecute')} — ${t(`scenario.label.${selectedScenario}` as TranslationKey)}`}
          </Button>
        </div>
      )}
    </div>
  )
}
