import { useCallback, useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { Check, X, HelpCircle } from 'lucide-react';
import { apiService, type ReviewFinding } from '@/services/api';
import { useToast, withToast } from '@/components/toast';

/**
 * Reviewer workspace (build item 5): one ranked queue across stress,
 * contradictions, toxicity and evidence scores. Keyboard-first:
 * A accept · R reject · ? needs review · J/K or arrows move.
 */
export function ReviewerWorkspace() {
  const [params] = useSearchParams();
  const toast = useToast();
  const [caseId, setCaseId] = useState(params.get('case') || '');
  const [findings, setFindings] = useState<ReviewFinding[]>([]);
  const [active, setActive] = useState(0);
  const [note, setNote] = useState('');
  const [loaded, setLoaded] = useState(false);

  const load = useCallback(async (id: string) => {
    if (!id.trim()) return;
    const data = await withToast(() => apiService.reviewerFindings(id.trim()));
    if (data) {
      setFindings(data);
      setActive(0);
      setLoaded(true);
    }
  }, []);

  useEffect(() => {
    const initial = params.get('case');
    if (!initial) return;
    let cancelled = false;
    apiService
      .reviewerFindings(initial)
      .then((data) => {
        if (!cancelled) {
          setFindings(data);
          setLoaded(true);
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const decide = async (decision: string) => {
    const finding = findings[active];
    if (!finding || !caseId.trim()) return;
    const saved = await withToast(() =>
      apiService.reviewerDecision(caseId.trim(), { finding_id: finding.id, decision, note, reviewer: '' }),
    );
    if (saved) {
      setFindings((current) => current.map((f, i) => (i === active ? { ...f, decision } : f)));
      setNote('');
      toast.push('success', `Finding ${decision}`);
      setActive((current) => Math.min(current + 1, Math.max(0, findings.length - 1)));
    }
  };

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.target as HTMLElement)?.tagName === 'INPUT' || (event.target as HTMLElement)?.tagName === 'TEXTAREA') return;
      if (!findings.length) return;
      const key = event.key.toLowerCase();
      if (key === 'a') void decide('accepted');
      else if (key === 'r') void decide('rejected');
      else if (key === '?') void decide('needs_review');
      else if (key === 'j' || event.key === 'ArrowDown') setActive((v) => Math.min(v + 1, findings.length - 1));
      else if (key === 'k' || event.key === 'ArrowUp') setActive((v) => Math.max(v - 1, 0));
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [findings, active, caseId, note]);

  const current = findings[active];

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-3xl font-bold text-gray-900 dark:text-gray-100">Reviewer workspace</h1>
        <p className="text-gray-600 dark:text-gray-300">
          Ranked by severity. Keyboard: <code>A</code> accept · <code>R</code> reject · <code>?</code> needs review · <code>J/K</code> move.
        </p>
      </header>

      <section className="flex gap-2">
        <input
          value={caseId}
          onChange={(e) => setCaseId(e.target.value)}
          placeholder="CASE-XXXXXXXX"
          className="rounded border px-3 py-2 text-sm dark:bg-gray-800 dark:text-gray-100"
          aria-label="Case ID"
        />
        <button type="button" onClick={() => void load(caseId)} className="rounded bg-blue-600 px-4 py-2 text-sm text-white">
          Load findings
        </button>
      </section>

      {loaded && findings.length === 0 && <p className="text-sm text-gray-500">No findings for this case yet. Run analysis first.</p>}

      {current && (
        <div className="grid gap-4 lg:grid-cols-[1fr_320px]">
          <section className="rounded-xl border bg-white p-5 dark:bg-gray-900 dark:border-gray-700">
            <div className="flex items-center justify-between">
              <span className="text-xs uppercase tracking-wide text-gray-500">
                #{current.rank} · {current.kind} · score {current.score ?? '—'}
              </span>
              {current.decision && <span className="rounded bg-gray-100 px-2 py-1 text-xs dark:bg-gray-800 dark:text-gray-100">{current.decision}</span>}
            </div>
            <h2 className="mt-2 text-xl font-semibold text-gray-900 dark:text-gray-100">{current.ref}</h2>
            <pre className="mt-3 overflow-x-auto rounded bg-gray-50 p-3 text-xs dark:bg-gray-800 dark:text-gray-200">
              {JSON.stringify(current.detail ?? {}, null, 2)}
            </pre>
            <p className="mt-3 text-sm text-gray-500">
              Audio–transcript sync: open the finding in Audio Analysis to hear the source note beside its transcript.
            </p>
            <input
              value={note}
              onChange={(e) => setNote(e.target.value)}
              placeholder="Reviewer note (optional, stored with the decision)"
              className="mt-4 w-full rounded border px-3 py-2 text-sm dark:bg-gray-800 dark:text-gray-100"
              aria-label="Reviewer note"
            />
            <div className="mt-3 flex gap-2">
              <button type="button" onClick={() => void decide('accepted')} className="flex items-center gap-1 rounded bg-green-600 px-3 py-2 text-sm text-white">
                <Check className="h-4 w-4" /> Accept (A)
              </button>
              <button type="button" onClick={() => void decide('rejected')} className="flex items-center gap-1 rounded bg-red-600 px-3 py-2 text-sm text-white">
                <X className="h-4 w-4" /> Reject (R)
              </button>
              <button type="button" onClick={() => void decide('needs_review')} className="flex items-center gap-1 rounded border px-3 py-2 text-sm dark:text-gray-100">
                <HelpCircle className="h-4 w-4" /> Needs review (?)
              </button>
            </div>
          </section>

          <aside className="max-h-[480px] overflow-y-auto rounded-xl border bg-white p-2 dark:bg-gray-900 dark:border-gray-700">
            {findings.map((finding, index) => (
              <button
                key={finding.id}
                type="button"
                onClick={() => setActive(index)}
                className={`block w-full rounded px-3 py-2 text-left text-sm ${
                  index === active ? 'bg-blue-50 text-blue-900 dark:bg-gray-800 dark:text-gray-100' : 'hover:bg-gray-50 dark:text-gray-200'
                }`}
              >
                <span className="font-medium">#{finding.rank} {finding.kind}</span> · {finding.ref}
                <span className="block text-xs text-gray-500">
                  score {finding.score ?? '—'}{finding.decision ? ` · ${finding.decision}` : ''}
                </span>
              </button>
            ))}
          </aside>
        </div>
      )}
    </div>
  );
}
