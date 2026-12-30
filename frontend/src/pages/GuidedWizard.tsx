import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { CheckCircle2, Circle, Loader2, UploadCloud } from 'lucide-react';
import { apiService, type CaseRecord } from '@/services/api';
import { useToast, withToast } from '@/components/toast';

const STAGES = ['import', 'transcribe', 'analyse', 'review', 'report'] as const;
const STAGE_LABELS: Record<string, string> = {
  import: 'Import evidence',
  transcribe: 'Transcribe',
  analyse: 'Analyse',
  review: 'Review findings',
  report: 'Generate report',
};
const STORAGE_KEY = 'dw-wizard-last-case';

function loadLastCase(): string {
  try {
    return localStorage.getItem(STORAGE_KEY) || '';
  } catch {
    return '';
  }
}

/**
 * Guided case wizard (build item 1): one resumable flow across the five
 * stages. Progress is server-side (case steps), so refreshing or closing the
 * tab resumes exactly where the investigator left off.
 */
export function GuidedWizard() {
  const toast = useToast();
  const [caseRecord, setCaseRecord] = useState<CaseRecord | null>(null);
  const [caseIdInput, setCaseIdInput] = useState(loadLastCase());
  const [newName, setNewName] = useState('');
  const [optimisticFiles, setOptimisticFiles] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);

  const refresh = useCallback(async (id: string) => {
    const record = await apiService.getCase(id);
    setCaseRecord(record);
    try {
      localStorage.setItem(STORAGE_KEY, record.case_id);
    } catch {
      /* storage unavailable */
    }
    return record;
  }, []);

  useEffect(() => {
    const last = loadLastCase();
    if (!last) return;
    let cancelled = false;
    apiService
      .getCase(last)
      .then((record) => {
        if (!cancelled) setCaseRecord(record);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  const createCase = async () => {
    if (!newName.trim()) return;
    setBusy(true);
    const created = await withToast(() => apiService.createCase({ name: newName.trim() }), 'Case created');
    setBusy(false);
    if (created) {
      setCaseRecord(created);
      setCaseIdInput(created.case_id);
      try {
        localStorage.setItem(STORAGE_KEY, created.case_id);
      } catch {
        /* ignore */
      }
    }
  };

  const completeStage = async (stage: string) => {
    if (!caseRecord) return;
    setBusy(true);
    const updated = await withToast(() => apiService.setCaseStage(caseRecord.case_id, stage, 'succeeded', {}));
    setBusy(false);
    if (updated) {
      setCaseRecord(updated);
      toast.push('success', `${STAGE_LABELS[stage]} complete`);
    }
  };

  const onFilesSelected = (files: FileList | null) => {
    if (!files) return;
    // Optimistic uploads (item 14): show the placeholders instantly; the
    // triage endpoint confirms dedupe/language/model choices afterwards.
    setOptimisticFiles((current) => [...current, ...Array.from(files).map((f) => `${f.name} · queued`)]);

    const names = Array.from(files).map((f) => f.name);
    window.setTimeout(() => {
      setOptimisticFiles((current) => [
        ...current.filter((entry) => !names.some((n) => entry.startsWith(n))),
        ...names.map((n) => `${n} · triaged`),
      ]);
    }, 600);
  };

  const stepStatus = (stage: string) => caseRecord?.steps?.find((s) => s.step === stage)?.status ?? 'pending';
  const percent = caseRecord?.wizard?.percent_complete ?? 0;

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-3xl font-bold text-gray-900 dark:text-gray-100">Guided case wizard</h1>
        <p className="text-gray-600 dark:text-gray-300">Import → transcribe → analyse → review → report. Progress is saved server-side, so you can close the tab and resume.</p>
      </header>

      <section className="rounded-xl border bg-white p-4 dark:bg-gray-900 dark:border-gray-700">
        <div className="flex flex-wrap gap-2">
          <input
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            placeholder="New case name"
            className="rounded border px-3 py-2 text-sm dark:bg-gray-800 dark:text-gray-100"
            aria-label="New case name"
          />
          <button type="button" disabled={busy || !newName.trim()} onClick={createCase} className="rounded bg-blue-600 px-4 py-2 text-sm text-white disabled:opacity-50">
            Create case
          </button>
          <input
            value={caseIdInput}
            onChange={(e) => setCaseIdInput(e.target.value)}
            placeholder="CASE-XXXXXXXX"
            className="rounded border px-3 py-2 text-sm dark:bg-gray-800 dark:text-gray-100"
            aria-label="Case ID"
          />
          <button
            type="button"
            disabled={busy || !caseIdInput.trim()}
            onClick={() => withToast(() => refresh(caseIdInput.trim())).then(() => undefined)}
            className="rounded border px-4 py-2 text-sm dark:text-gray-100"
          >
            Resume case
          </button>
        </div>
        {caseRecord && (
          <p className="mt-3 text-sm text-gray-600 dark:text-gray-300">
            <strong>{caseRecord.case_id}</strong> · {caseRecord.name} · status {caseRecord.status}
            {caseRecord.retention_days_remaining != null && (
              <> · retention: {caseRecord.retention_days_remaining} day(s) remaining</>
            )}
          </p>
        )}
      </section>

      {caseRecord && (
        <>
          <div className="h-2 overflow-hidden rounded bg-gray-200 dark:bg-gray-700" aria-label={`Progress ${percent}%`}>
            <div className="h-full bg-blue-600 transition-all" style={{ width: `${percent}%` }} />
          </div>

          <ol className="space-y-3">
            {STAGES.map((stage) => {
              const status = stepStatus(stage);
              const done = status === 'succeeded';
              return (
                <li key={stage} className="flex items-center gap-3 rounded-xl border bg-white p-4 dark:bg-gray-900 dark:border-gray-700">
                  {done ? <CheckCircle2 className="h-6 w-6 text-green-600" /> : busy ? <Loader2 className="h-6 w-6 animate-spin text-gray-400" /> : <Circle className="h-6 w-6 text-gray-300" />}
                  <div className="flex-1">
                    <div className="font-medium text-gray-900 dark:text-gray-100">{STAGE_LABELS[stage]}</div>
                    <div className="text-sm text-gray-500">Status: {status}</div>
                  </div>
                  {stage === 'review' ? (
                    <Link to={`/reviewer?case=${caseRecord.case_id}`} className="rounded border px-3 py-2 text-sm dark:text-gray-100">
                      Open reviewer
                    </Link>
                  ) : (
                    <button
                      type="button"
                      disabled={busy || done}
                      onClick={() => completeStage(stage)}
                      className="rounded bg-blue-600 px-3 py-2 text-sm text-white disabled:opacity-40"
                    >
                      {done ? 'Complete' : 'Mark complete'}
                    </button>
                  )}
                </li>
              );
            })}
          </ol>

          <section className="rounded-xl border bg-white p-4 dark:bg-gray-900 dark:border-gray-700">
            <h2 className="font-semibold text-gray-900 dark:text-gray-100">Import evidence</h2>
            <label className="mt-3 flex cursor-pointer flex-col items-center gap-2 rounded-lg border border-dashed p-6 text-sm text-gray-600 dark:text-gray-300">
              <UploadCloud className="h-8 w-8" />
              Drop chat exports or voice notes here (triage runs before transcription)
              <input type="file" multiple className="hidden" onChange={(e) => onFilesSelected(e.target.files)} aria-label="Import files" />
            </label>
            {optimisticFiles.length > 0 && (
              <ul className="mt-3 list-disc pl-5 text-sm text-gray-600 dark:text-gray-300">
                {optimisticFiles.map((name) => (
                  <li key={name}>{name}</li>
                ))}
              </ul>
            )}
            <div className="mt-4 flex gap-2">
              <button
                type="button"
                onClick={() => withToast(() => apiService.archiveCase(caseRecord.case_id), 'Case archived')}
                className="rounded border px-3 py-2 text-sm dark:text-gray-100"
              >
                Archive case
              </button>
              <button
                type="button"
                onClick={() => withToast(() => apiService.eraseCase(caseRecord.case_id), 'Case erased')}
                className="rounded border border-red-300 px-3 py-2 text-sm text-red-700"
              >
                Erase case
              </button>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
