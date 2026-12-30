import { afterEach, describe, expect, it, vi } from 'vitest';
import { apiService } from './api';

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('apiService.analyzeChat', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('posts the export as multipart form data and returns the analysis', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse({
        success: true,
        metadata: { total_messages: 2 },
        statistics: { messages_per_participant: { Alice: 2 } },
        messages: [],
        preview_count: 0,
        total_messages: 2,
      })
    );
    vi.stubGlobal('fetch', fetchMock);

    const file = new File(['[1/1/2026, 10:00:00] Alice: hi'], 'chat.txt', {
      type: 'text/plain',
    });
    const result = await apiService.analyzeChat(file);

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toContain('/api/chat/analyze');
    expect(init.method).toBe('POST');
    expect(init.body).toBeInstanceOf(FormData);
    expect((init.body as FormData).get('file')).toBe(file);
    expect(result.success).toBe(true);
    expect(result.metadata?.total_messages).toBe(2);
  });

  it('surfaces the backend error detail', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(jsonResponse({ detail: 'Unsupported file type' }, 400))
    );

    const result = await apiService.analyzeChat(new File(['x'], 'chat.pdf'));

    expect(result.success).toBe(false);
    expect(result.message).toBe('Unsupported file type');
  });

  it('reports a network failure without throwing', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('network down')));

    const result = await apiService.analyzeChat(new File(['x'], 'chat.txt'));

    expect(result.success).toBe(false);
    expect(result.message).toBe('network down');
  });
});
