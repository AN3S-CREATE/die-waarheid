import { useState } from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import {
  Upload,
  MessageSquare,
  Users,
  Calendar,
  FileText,
  AlertCircle,
  CheckCircle,
  Clock,
} from 'lucide-react';
import { apiService, type ChatAnalysisResponse } from '@/services/api';

const HOURS = Array.from({ length: 24 }, (_, hour) => hour);

function formatDateTime(value: string | null): string {
  if (!value) return 'Unknown';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

export function ChatAnalysis() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<ChatAnalysisResponse | null>(null);

  const handleFileSelect = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      setSelectedFile(file);
      setResult(null);
    }
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;

    setIsAnalyzing(true);
    setResult(null);
    try {
      const response = await apiService.analyzeChat(selectedFile);
      setResult(response);
    } finally {
      setIsAnalyzing(false);
    }
  };

  const metadata = result?.metadata;
  const statistics = result?.statistics;

  const participants = Object.entries(statistics?.messages_per_participant ?? {}).sort(
    (a, b) => b[1] - a[1]
  );
  const maxParticipantCount = Math.max(1, ...participants.map(([, count]) => count));

  const hourCounts: Record<number, number> = {};
  Object.entries(statistics?.messages_per_hour ?? {}).forEach(([hour, count]) => {
    hourCounts[Number(hour)] = count;
  });
  const maxHourCount = Math.max(1, ...Object.values(hourCounts));

  const messageTypes = Object.entries(statistics?.message_types ?? {}).sort(
    (a, b) => b[1] - a[1]
  );

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold text-gray-900 mb-2">Chat Analysis</h1>
        <p className="text-gray-600">
          Analyze WhatsApp chat exports for participant activity, message types and timing patterns
        </p>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Upload Chat Export</CardTitle>
          <CardDescription>
            WhatsApp &gt; chat &gt; Export chat &gt; Without media - upload the resulting .txt file
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">Chat Export (.txt)</label>
            <Input type="file" accept=".txt" onChange={handleFileSelect} className="cursor-pointer" />
            {selectedFile && (
              <p className="mt-2 text-sm text-gray-600">
                Selected: {selectedFile.name} ({(selectedFile.size / 1024).toFixed(1)} KB)
              </p>
            )}
          </div>

          <Button
            onClick={handleAnalyze}
            disabled={!selectedFile || isAnalyzing}
            className="w-full md:w-auto"
            size="lg"
          >
            {isAnalyzing ? (
              <>Analyzing...</>
            ) : (
              <>
                <Upload className="w-4 h-4 mr-2" />
                Analyze Chat
              </>
            )}
          </Button>

          <p className="text-xs text-gray-500">
            The export is processed locally by the backend and is not stored after analysis.
          </p>
        </CardContent>
      </Card>

      {result && !result.success && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center space-x-2 text-red-600">
              <AlertCircle className="w-5 h-5" />
              <span>Analysis Failed</span>
            </CardTitle>
          </CardHeader>
          <CardContent>
            <p className="text-red-600">{result.message ?? 'Unknown error'}</p>
          </CardContent>
        </Card>
      )}

      {result?.success && metadata && statistics && (
        <>
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center space-x-2">
                <CheckCircle className="w-5 h-5 text-green-600" />
                <span>Overview</span>
              </CardTitle>
              <CardDescription>
                {formatDateTime(metadata.start_date)} - {formatDateTime(metadata.end_date)}
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                <div className="border border-gray-200 rounded-lg p-4">
                  <div className="flex items-center space-x-2 text-gray-500 mb-1">
                    <MessageSquare className="w-4 h-4" />
                    <span className="text-sm">Messages</span>
                  </div>
                  <p className="text-2xl font-bold text-gray-900">{metadata.total_messages}</p>
                </div>
                <div className="border border-gray-200 rounded-lg p-4">
                  <div className="flex items-center space-x-2 text-gray-500 mb-1">
                    <Users className="w-4 h-4" />
                    <span className="text-sm">Participants</span>
                  </div>
                  <p className="text-2xl font-bold text-gray-900">{metadata.unique_senders}</p>
                </div>
                <div className="border border-gray-200 rounded-lg p-4">
                  <div className="flex items-center space-x-2 text-gray-500 mb-1">
                    <Calendar className="w-4 h-4" />
                    <span className="text-sm">Days Covered</span>
                  </div>
                  <p className="text-2xl font-bold text-gray-900">{metadata.duration_days}</p>
                </div>
                <div className="border border-gray-200 rounded-lg p-4">
                  <div className="flex items-center space-x-2 text-gray-500 mb-1">
                    <FileText className="w-4 h-4" />
                    <span className="text-sm">Avg Length</span>
                  </div>
                  <p className="text-2xl font-bold text-gray-900">
                    {Math.round(statistics.average_message_length)}
                  </p>
                </div>
              </div>
            </CardContent>
          </Card>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card>
              <CardHeader>
                <CardTitle>Messages per Participant</CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                {participants.length === 0 && (
                  <p className="text-sm text-gray-500">No participant messages found.</p>
                )}
                {participants.map(([name, count]) => (
                  <div key={name}>
                    <div className="flex justify-between text-sm mb-1">
                      <span className="font-medium text-gray-900 truncate">{name}</span>
                      <span className="text-gray-500">{count}</span>
                    </div>
                    <div className="h-2 bg-gray-100 rounded">
                      <div
                        className="h-2 bg-blue-600 rounded"
                        style={{ width: `${(count / maxParticipantCount) * 100}%` }}
                      />
                    </div>
                  </div>
                ))}
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Message Types</CardTitle>
              </CardHeader>
              <CardContent>
                <div className="flex flex-wrap gap-2">
                  {messageTypes.length === 0 && (
                    <p className="text-sm text-gray-500">No messages found.</p>
                  )}
                  {messageTypes.map(([type, count]) => (
                    <span
                      key={type}
                      className="inline-flex items-center rounded-full bg-gray-100 px-3 py-1 text-sm text-gray-700"
                    >
                      {type}
                      <span className="ml-2 rounded-full bg-white px-2 text-xs font-medium text-gray-900">
                        {count}
                      </span>
                    </span>
                  ))}
                </div>
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Activity by Hour</CardTitle>
              <CardDescription>Message volume across the day (00h - 23h)</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="flex items-end gap-1 h-20">
                {HOURS.map((hour) => {
                  const count = hourCounts[hour] ?? 0;
                  return (
                    <div
                      key={hour}
                      className="flex-1 bg-blue-500 rounded-t hover:bg-blue-600"
                      title={`${hour}:00 - ${count} messages`}
                      style={{
                        height: `${(count / maxHourCount) * 100}%`,
                        minHeight: count > 0 ? '2px' : 0,
                      }}
                    />
                  );
                })}
              </div>
              <div className="mt-2 flex justify-between text-xs text-gray-400">
                <span>00h</span>
                <span>06h</span>
                <span>12h</span>
                <span>18h</span>
                <span>23h</span>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Message Preview</CardTitle>
              <CardDescription>
                Showing {result.preview_count} of {result.total_messages} messages
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="max-h-96 overflow-y-auto space-y-3 pr-2">
                {result.messages?.map((message, index) => (
                  <div
                    key={index}
                    className={`border-l-2 pl-3 ${
                      message.is_system ? 'border-gray-200' : 'border-blue-400'
                    }`}
                  >
                    <div className="flex flex-wrap items-center gap-2 text-xs text-gray-500">
                      <span className="font-semibold text-gray-700">{message.sender}</span>
                      <Clock className="w-3 h-3" />
                      <span>{formatDateTime(message.timestamp)}</span>
                      <span className="rounded bg-gray-100 px-1.5 py-0.5">
                        {message.message_type}
                      </span>
                    </div>
                    <p
                      className={`text-sm whitespace-pre-wrap ${
                        message.is_system ? 'text-gray-400 italic' : 'text-gray-800'
                      }`}
                    >
                      {message.text}
                    </p>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>
        </>
      )}
    </div>
  );
}
