import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Search } from 'lucide-react';

/** Ctrl/Cmd+K command palette linking to every primary surface (item 14). */
const COMMANDS = [
  { label: 'Guided case wizard', path: '/wizard' },
  { label: 'Reviewer workspace', path: '/reviewer' },
  { label: 'Investigation dashboard', path: '/dashboard' },
  { label: 'Transcription', path: '/transcribe' },
  { label: 'Audio analysis', path: '/audio-analysis' },
  { label: 'Chat analysis', path: '/chat-analysis' },
  { label: 'Speaker profiles', path: '/speaker-training' },
  { label: 'Home', path: '/' },
];

export function CommandPalette() {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const navigate = useNavigate();

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setOpen((value) => !value);
      }
      if (event.key === 'Escape') setOpen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  if (!open) return null;
  const filtered = COMMANDS.filter((c) => c.label.toLowerCase().includes(query.toLowerCase()));

  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center bg-black/40 pt-24" onClick={() => setOpen(false)}>
      <div className="w-full max-w-md rounded-xl bg-white shadow-xl" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Command palette">
        <div className="flex items-center gap-2 border-b px-4 py-3">
          <Search className="h-4 w-4 text-gray-400" />
          <input
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Jump to…"
            className="flex-1 outline-none text-sm"
            aria-label="Search commands"
          />
        </div>
        <ul className="max-h-64 overflow-y-auto p-2">
          {filtered.map((command) => (
            <li key={command.path}>
              <button
                type="button"
                className="w-full rounded px-3 py-2 text-left text-sm hover:bg-blue-50"
                onClick={() => {
                  navigate(command.path);
                  setOpen(false);
                  setQuery('');
                }}
              >
                {command.label}
              </button>
            </li>
          ))}
          {filtered.length === 0 && <li className="px-3 py-2 text-sm text-gray-500">No matching destination</li>}
        </ul>
      </div>
    </div>
  );
}
