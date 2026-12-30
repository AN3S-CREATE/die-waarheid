import { Link, useLocation } from 'react-router-dom';
import { Home, Users, Mic, FileAudio, MessageSquare, BarChart3, Wand2, ClipboardCheck, Moon, Sun } from 'lucide-react';
import { useEffect, useState } from 'react';

export function Layout({ children }: { children: React.ReactNode }) {
  const location = useLocation();
  const [dark, setDark] = useState(() => document.documentElement.classList.contains('dark'));

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
    try {
      localStorage.setItem('dw-theme', dark ? 'dark' : 'light');
    } catch {
      /* storage unavailable */
    }
  }, [dark]);

  const navItems = [
    { path: '/', icon: Home, label: 'Home' },
    { path: '/wizard', icon: Wand2, label: 'Guided Wizard' },
    { path: '/reviewer', icon: ClipboardCheck, label: 'Reviewer' },
    { path: '/dashboard', icon: BarChart3, label: 'Investigation Dashboard' },
    { path: '/transcribe', icon: Mic, label: 'Transcription' },
    { path: '/audio-analysis', icon: FileAudio, label: 'Audio Analysis' },
    { path: '/chat-analysis', icon: MessageSquare, label: 'Chat Analysis' },
    { path: '/speaker-training', icon: Users, label: 'Speaker Profiles' },
  ];

  return (
    <div className="min-h-screen bg-gray-50 dark:bg-gray-950 dark:text-gray-100">
      {/* Header */}
      <header className="bg-white border-b border-gray-200 dark:bg-gray-900 dark:border-gray-700">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex justify-between items-center h-16">
            <div className="flex items-center min-w-0">
              <h1 className="text-xl sm:text-2xl font-bold text-gray-900 truncate">
                🕵️ Die Waarheid
              </h1>
              <span className="ml-3 text-sm text-gray-500 hidden sm:inline">
                Forensic Analysis Platform
              </span>
            </div>
            <div className="flex items-center gap-2">
              <span className="hidden md:inline text-xs text-gray-400">Ctrl+K to jump</span>
              <button
                type="button"
                onClick={() => setDark((value) => !value)}
                aria-label={dark ? 'Switch to light mode' : 'Switch to dark mode'}
                className="rounded-lg border px-3 py-2 text-sm text-gray-700 hover:bg-gray-100 dark:text-gray-200 dark:hover:bg-gray-800"
              >
                {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
              </button>
            </div>
          </div>
        </div>
      </header>

      <div className="flex flex-col md:flex-row">
        {/* Sidebar: vertical on desktop, scrollable top bar on mobile */}
        <aside className="w-full md:w-64 bg-white border-b md:border-b-0 md:border-r border-gray-200 md:min-h-[calc(100vh-4rem)] dark:bg-gray-900 dark:border-gray-700">
          <nav className="p-2 md:p-4 flex md:block gap-1 md:gap-0 overflow-x-auto md:space-y-2">
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = location.pathname === item.path;

              return (
                <Link
                  key={item.path}
                  to={item.path}
                  className={`flex items-center space-x-3 px-4 py-3 rounded-lg transition-colors whitespace-nowrap shrink-0 md:shrink ${
                    isActive
                      ? 'bg-blue-50 text-blue-700 font-medium'
                      : 'text-gray-700 hover:bg-gray-100'
                  }`}
                >
                  <Icon className="w-5 h-5" />
                  <span>{item.label}</span>
                </Link>
              );
            })}
          </nav>
        </aside>

        {/* Main Content */}
        <main className="flex-1 p-4 md:p-8 min-w-0">
          <div className="max-w-6xl mx-auto">
            {children}
          </div>
        </main>
      </div>
    </div>
  );
}
