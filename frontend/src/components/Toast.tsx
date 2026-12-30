import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { AlertTriangle, CheckCircle2, Info, X } from 'lucide-react';
import { ToastContext, type ToastKind } from './toast';

/**
 * Toast provider (build item 14): API failures surface as visible,
 * dismissible messages instead of silent console.error calls.
 * Hooks/helpers live in ./toast to satisfy Fast Refresh.
 */

interface Toast {
  id: number;
  kind: ToastKind;
  message: string;
}

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<Toast[]>([]);

  const push = useCallback((kind: ToastKind, message: string) => {
    const id = Date.now() + Math.random();
    setToasts((current) => [...current.slice(-4), { id, kind, message }]);
    window.setTimeout(() => setToasts((current) => current.filter((t) => t.id !== id)), 6000);
  }, []);

  const pushRef = useRef(push);
  useEffect(() => {
    pushRef.current = push;
  }, [push]);

  useEffect(() => {
    const handler = (event: Event) => {
      const detail = (event as CustomEvent<{ kind: ToastKind; message: string }>).detail;
      pushRef.current(detail.kind, detail.message);
    };
    window.addEventListener('dw-toast', handler);
    return () => window.removeEventListener('dw-toast', handler);
  }, []);

  const Icon = { success: CheckCircle2, error: AlertTriangle, info: Info } as const;

  return (
    <ToastContext.Provider value={{ push }}>
      {children}
      <div className="fixed bottom-4 right-4 z-50 space-y-2" role="status" aria-live="polite">
        {toasts.map((toast) => {
          const ToastIcon = Icon[toast.kind];
          return (
            <div
              key={toast.id}
              className={`flex items-start gap-2 rounded-lg border px-4 py-3 shadow-lg text-sm max-w-sm ${
                toast.kind === 'error'
                  ? 'border-red-300 bg-red-50 text-red-900'
                  : toast.kind === 'success'
                    ? 'border-green-300 bg-green-50 text-green-900'
                    : 'border-blue-300 bg-blue-50 text-blue-900'
              }`}
            >
              <ToastIcon className="h-5 w-5 shrink-0" />
              <span className="flex-1">{toast.message}</span>
              <button type="button" aria-label="Dismiss" onClick={() => setToasts((c) => c.filter((t) => t.id !== toast.id))}>
                <X className="h-4 w-4" />
              </button>
            </div>
          );
        })}
      </div>
    </ToastContext.Provider>
  );
}
