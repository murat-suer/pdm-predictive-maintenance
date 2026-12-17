import { useState } from 'react'
import { Link } from 'react-router-dom'
import { useI18n } from '../i18n'

const STORAGE_KEY = 'pdm-demo-guide-dismissed'
export const DEMO_MACHINE = 'AC-201'

/**
 * First-visit guide: tells a visitor how to see the whole closed loop
 * (fault → detection → decision → maintenance → audit) in a few minutes.
 * Dismissible; the choice is remembered in localStorage.
 */
export default function DemoGuide() {
  const { t } = useI18n()
  const [hidden, setHidden] = useState(() => localStorage.getItem(STORAGE_KEY) === '1')
  if (hidden) return null

  const steps = [t('guide.step1'), t('guide.step2'), t('guide.step3'), t('guide.step4')]
  return (
    <div className="mb-4 rounded-lg border border-info/40 bg-info/10 px-4 py-3">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="text-sm font-semibold text-text-primary m-0">{t('guide.title')}</p>
          <ol className="list-decimal mt-2 mb-0 pl-5 text-[13px] leading-relaxed text-text-secondary flex flex-col gap-0.5">
            {steps.map((s) => (
              <li key={s}>{s}</li>
            ))}
          </ol>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <Link
            to={`/machines/${DEMO_MACHINE}#demo-controls`}
            className="rounded-md bg-info px-3 py-1.5 text-[13px] font-semibold text-white no-underline hover:opacity-90"
          >
            {t('guide.cta')}
          </Link>
          <button
            type="button"
            onClick={() => {
              localStorage.setItem(STORAGE_KEY, '1')
              setHidden(true)
            }}
            className="rounded-md border border-border-subtle px-2.5 py-1.5 text-[12px] text-text-tertiary hover:text-text-secondary"
          >
            {t('guide.dismiss')}
          </button>
        </div>
      </div>
    </div>
  )
}
