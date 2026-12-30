import { createContext, useContext } from 'react';

/**
 * Toast context + helpers (build item 14), kept separate from the provider
 * component so React Fast Refresh stays happy.
 */
export type ToastKind = 'success' | 'error' | 'info';

export const ToastContext = createContext<{ push: (kind: ToastKind, message: string) => void }>({
  push: () => {},
});

export function useToast() {
  return useContext(ToastContext);
}

export async function withToast<T>(action: () => Promise<T>, successMessage?: string): Promise<T | undefined> {
  try {
    const result = await action();
    if (successMessage) {
      window.dispatchEvent(new CustomEvent('dw-toast', { detail: { kind: 'success', message: successMessage } }));
    }
    return result;
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Request failed';
    window.dispatchEvent(new CustomEvent('dw-toast', { detail: { kind: 'error', message } }));
    return undefined;
  }
}
