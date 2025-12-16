import React, { useState, useEffect, useRef, useCallback } from 'react';

const API = 'http://localhost:8000';
const WS_URL = 'ws://localhost:8000/ws';

export default function App() {
  const [tab, setTab] = useState('interview');
  const [ws, setWs] = useState(null);
  const [connected, setConnected] = useState(false);
  
  useEffect(() => {
    const socket = new WebSocket(WS_URL);
    socket.onopen = () => setConnected(true);
    socket.onclose = () => setConnected(false);
    socket.onerror = () => setConnected(false);
    setWs(socket);
    return () => socket.close();
  }, []);
  
  return (
    <div className="min-h-screen bg-[#0a0a0f] text-white">
      <Header tab={tab} setTab={setTab} connected={connected} />
      <main className="max-w-7xl mx-auto px-4 py-6">
        {tab === 'prepare' && <PrepareTab ws={ws} />}
        {tab === 'interview' && <InterviewTab ws={ws} />}
        {tab === 'content' && <ContentTab />}
        {tab === 'negotiate' && <NegotiateTab />}
        {tab === 'progress' && <ProgressTab />}
      </main>
    </div>
  );
}

function Header({ tab, setTab, connected }) {
  const tabs = [
    { id: 'prepare', icon: '🎯', label: 'Prepare' },
    { id: 'interview', icon: '🎤', label: 'Practice' },
    { id: 'content', icon: '✍️', label: 'Content' },
    { id: 'negotiate', icon: '💰', label: 'Negotiate' },
    { id: 'progress', icon: '📈', label: 'Progress' },
  ];
  
  return (
    <header className="border-b border-gray-800 bg-[#0d0d14]/80 backdrop-blur-xl sticky top-0 z-50">
      <div className="max-w-7xl mx-auto px-4 py-3 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-violet-500 to-fuchsia-500 flex items-center justify-center text-lg font-bold">
            CI
          </div>
          <div>
            <h1 className="text-lg font-bold bg-gradient-to-r from-violet-400 to-fuchsia-400 bg-clip-text text-transparent">
              Career Intel
            </h1>
            <div className="flex items-center gap-2 text-xs">
              <span className={`w-2 h-2 rounded-full ${connected ? 'bg-green-500' : 'bg-red-500'}`} />
              <span className="text-gray-500">{connected ? 'Connected' : 'Disconnected'}</span>
            </div>
          </div>
        </div>
        
        <nav className="flex gap-1 bg-gray-900/50 rounded-lg p-1">
          {tabs.map(t => (
            <button
              key={t.id}
              onClick={() => setTab(t.id)}
              className={`px-4 py-2 rounded-md text-sm font-medium transition-all flex items-center gap-2 ${
                tab === t.id
                  ? 'bg-violet-600 text-white shadow-lg shadow-violet-500/25'
                  : 'text-gray-400 hover:text-white hover:bg-gray-800'
              }`}
            >
              <span>{t.icon}</span>
              <span className="hidden sm:inline">{t.label}</span>
            </button>
          ))}
        </nav>
      </div>
    </header>
  );
}

function AgentStream({ updates }) {
  const ref = useRef(null);
  
  useEffect(() => {
    if (ref.current) ref.current.scrollTop = ref.current.scrollHeight;
  }, [updates]);
  
  const icons = {
    planning: '🧠',
    planned: '📋',
    task_start: '⚡',
    task_complete: '✅',
    task_retry: '🔄',
    synthesizing: '🔮',
    error: '❌'
  };
  
  return (
    <div ref={ref} className="bg-gray-900/50 border border-gray-800 rounded-xl p-4 h-48 overflow-y-auto space-y-2 font-mono text-sm">
      {updates.length === 0 ? (
        <div className="text-gray-600 text-center py-8">Agent thoughts will appear here...</div>
      ) : (
        updates.map((u, i) => (
          <div key={i} className="flex items-start gap-2 animate-fadeIn">
            <span>{icons[u.type] || '📌'}</span>
            <span className="text-gray-400">
              {u.type === 'task_start' && `${u.agent} working on ${u.task}...`}
              {u.type === 'task_complete' && `${u.task} completed ${u.success ? '✓' : '✗'}`}
              {u.type === 'task_retry' && `Retrying ${u.task}: ${u.reason}`}
              {u.type === 'planning' && `Planning: ${u.request?.slice(0, 50)}...`}
              {u.type === 'planned' && `Created ${u.tasks?.length} tasks`}
              {u.type === 'synthesizing' && 'Combining results...'}
            </span>
          </div>
        ))
      )}
    </div>
  );
}

function PrepareTab({ ws }) {
  const [company, setCompany] = useState('');
  const [role, setRole] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [updates, setUpdates] = useState([]);
  
  const handleSubmit = async () => {
    if (!company || !role) return;
    setLoading(true);
    setResult(null);
    setUpdates([]);
    
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.onmessage = (e) => {
        const data = JSON.parse(e.data);
        if (data.type === 'update') {
          setUpdates(prev => [...prev, data]);
        } else if (data.type === 'complete') {
          setResult(data.result);
          setLoading(false);
        }
      };
      ws.send(JSON.stringify({ action: 'prepare', context: { company, role } }));
    } else {
      try {
        const res = await fetch(`${API}/api/prepare`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ company, role })
        });
        const data = await res.json();
        setResult({ response: data.response });
      } catch (e) {
        alert('Error: ' + e.message);
      }
      setLoading(false);
    }
  };
  
  return (
    <div className="grid lg:grid-cols-3 gap-6">
      <div className="lg:col-span-1 space-y-4">
        <Card title="Interview Prep">
          <Input label="Company" value={company} onChange={setCompany} placeholder="Google, Meta, etc." />
          <Input label="Role" value={role} onChange={setRole} placeholder="Senior Software Engineer" />
          <Button onClick={handleSubmit} loading={loading} disabled={!company || !role}>
            🚀 Generate Preparation
          </Button>
        </Card>
        
        <Card title="Agent Activity">
          <AgentStream updates={updates} />
        </Card>
      </div>
      
      <div className="lg:col-span-2">
        <Card title="Preparation Materials" className="h-full">
          {result ? (
            <div className="prose prose-invert max-w-none">
              <div className="whitespace-pre-wrap text-gray-300 text-sm leading-relaxed">
                {result.response}
              </div>
            </div>
          ) : (
            <div className="flex items-center justify-center h-96 text-gray-600">
              Enter company and role to generate tailored preparation
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}

function InterviewTab({ ws }) {
  const [mode, setMode] = useState('setup');
  const [company, setCompany] = useState('');
  const [role, setRole] = useState('');
  const [session, setSession] = useState(null);
  const [answer, setAnswer] = useState('');
  const [loading, setLoading] = useState(false);
  const [feedback, setFeedback] = useState(null);
  const [history, setHistory] = useState([]);
  
  const startInterview = async () => {
    if (!company || !role) return;
    setLoading(true);
    
    try {
      const res = await fetch(`${API}/api/interview/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ company, role, count: 5 })
      });
      const data = await res.json();
      
      if (data.success) {
        setSession(data);
        setMode('practice');
        setHistory([]);
        setFeedback(null);
      }
    } catch (e) {
      alert('Error: ' + e.message);
    }
    setLoading(false);
  };
  
  const submitAnswer = async () => {
    if (!answer.trim()) return;
    setLoading(true);
    
    try {
      const res = await fetch(`${API}/api/interview/${session.session_id}/answer`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ answer, question: session.question })
      });
      const data = await res.json();
      
      setHistory(prev => [...prev, {
        question: session.question,
        answer,
        score: data.score?.score || 5
      }]);
      
      setFeedback(data);
      
      if (data.complete) {
        setMode('results');
      } else {
        setSession(prev => ({
          ...prev,
          question: data.next_question,
          question_num: data.question_num
        }));
      }
      
      setAnswer('');
    } catch (e) {
      alert('Error: ' + e.message);
    }
    setLoading(false);
  };
  
  if (mode === 'results') {
    const avg = history.reduce((a, h) => a + h.score, 0) / history.length;
    
    return (
      <div className="max-w-2xl mx-auto">
        <Card title="Interview Complete! 🎉">
          <div className="text-center mb-8">
            <div className="text-6xl font-bold bg-gradient-to-r from-violet-400 to-fuchsia-400 bg-clip-text text-transparent">
              {avg.toFixed(1)}
            </div>
            <div className="text-gray-400">Average Score</div>
          </div>
          
          <div className="space-y-3 mb-6">
            {history.map((h, i) => (
              <div key={i} className="bg-gray-900/50 rounded-lg p-4 flex justify-between items-center">
                <span className="text-sm text-gray-400 truncate flex-1 mr-4">Q{i+1}: {h.question.slice(0, 50)}...</span>
                <ScoreBadge score={h.score} />
              </div>
            ))}
          </div>
          
          <Button onClick={() => { setMode('setup'); setSession(null); }}>
            Start New Interview
          </Button>
        </Card>
      </div>
    );
  }
  
  if (mode === 'setup') {
    return (
      <div className="max-w-xl mx-auto">
        <Card title="Mock Interview">
          <div className="grid grid-cols-2 gap-4 mb-4">
            <Input label="Company" value={company} onChange={setCompany} placeholder="Google" />
            <Input label="Role" value={role} onChange={setRole} placeholder="SWE" />
          </div>
          <Button onClick={startInterview} loading={loading} disabled={!company || !role}>
            🎬 Start Interview
          </Button>
        </Card>
      </div>
    );
  }
  
  return (
    <div className="grid lg:grid-cols-2 gap-6">
      <Card title={`Question ${session?.question_num || 1} of ${session?.total || 5}`}>
        <div className="bg-gradient-to-br from-violet-900/30 to-fuchsia-900/30 border border-violet-500/20 rounded-xl p-6 mb-6">
          <p className="text-lg">{session?.question}</p>
        </div>
        
        <TextArea
          value={answer}
          onChange={setAnswer}
          placeholder="Type your answer here..."
          rows={8}
        />
        
        <Button onClick={submitAnswer} loading={loading} disabled={!answer.trim()} className="mt-4">
          Submit Answer
        </Button>
      </Card>
      
      <Card title="Live Feedback">
        {feedback ? (
          <div className="space-y-6">
            <div className="text-center">
              <div className="text-5xl font-bold text-violet-400">{feedback.score?.score || '?'}</div>
              <div className="text-gray-400">/10</div>
            </div>
            
            {feedback.score?.feedback && (
              <div className="space-y-3">
                {feedback.score.feedback.strengths?.map((s, i) => (
                  <div key={i} className="flex gap-2 text-green-400 text-sm">
                    <span>✅</span> {s}
                  </div>
                ))}
                {feedback.score.feedback.improvements?.map((s, i) => (
                  <div key={i} className="flex gap-2 text-yellow-400 text-sm">
                    <span>📈</span> {s}
                  </div>
                ))}
                {feedback.score.feedback.tips?.map((s, i) => (
                  <div key={i} className="flex gap-2 text-blue-400 text-sm">
                    <span>💡</span> {s}
                  </div>
                ))}
              </div>
            )}
            
            {feedback.coaching && (
              <div className="bg-gray-900/50 rounded-lg p-4 text-sm text-gray-300">
                {feedback.coaching.slice(0, 500)}
              </div>
            )}
          </div>
        ) : (
          <div className="flex items-center justify-center h-64 text-gray-600">
            Submit your answer to get feedback
          </div>
        )}
      </Card>
    </div>
  );
}

function ContentTab() {
  const [type, setType] = useState('cover_letter');
  const [company, setCompany] = useState('');
  const [role, setRole] = useState('');
  const [background, setBackground] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  
  const types = [
    { id: 'cover_letter', label: '📝 Cover Letter' },
    { id: 'resume_bullets', label: '📋 Resume Bullets' },
    { id: 'linkedin', label: '💼 LinkedIn' },
    { id: 'thank_you', label: '✉️ Thank You' },
  ];
  
  const generate = async () => {
    setLoading(true);
    try {
      const res = await fetch(`${API}/api/content`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ content_type: type, company, role, background })
      });
      const data = await res.json();
      setResult(data.response);
    } catch (e) {
      alert('Error: ' + e.message);
    }
    setLoading(false);
  };
  
  return (
    <div className="grid lg:grid-cols-2 gap-6">
      <Card title="Generate Content">
        <div className="flex flex-wrap gap-2 mb-4">
          {types.map(t => (
            <button
              key={t.id}
              onClick={() => setType(t.id)}
              className={`px-3 py-2 rounded-lg text-sm transition ${
                type === t.id ? 'bg-violet-600 text-white' : 'bg-gray-800 text-gray-300 hover:bg-gray-700'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
        
        <div className="grid grid-cols-2 gap-4 mb-4">
          <Input label="Company" value={company} onChange={setCompany} />
          <Input label="Role" value={role} onChange={setRole} />
        </div>
        
        <TextArea label="Background" value={background} onChange={setBackground} rows={4} />
        
        <Button onClick={generate} loading={loading} className="mt-4">
          ✨ Generate
        </Button>
      </Card>
      
      <Card title="Generated Content">
        {result ? (
          <div className="relative">
            <button
              onClick={() => navigator.clipboard.writeText(result)}
              className="absolute top-0 right-0 px-3 py-1 text-xs bg-gray-700 rounded hover:bg-gray-600"
            >
              Copy
            </button>
            <pre className="whitespace-pre-wrap text-sm text-gray-300 mt-8">{result}</pre>
          </div>
        ) : (
          <div className="flex items-center justify-center h-64 text-gray-600">
            Select type and generate content
          </div>
        )}
      </Card>
    </div>
  );
}

function NegotiateTab() {
  const [company, setCompany] = useState('');
  const [role, setRole] = useState('');
  const [location, setLocation] = useState('');
  const [experience, setExperience] = useState('');
  const [offer, setOffer] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  
  const analyze = async () => {
    setLoading(true);
    try {
      const res = await fetch(`${API}/api/negotiate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ company, role, location, experience, current_offer: offer })
      });
      const data = await res.json();
      setResult(data.response);
    } catch (e) {
      alert('Error: ' + e.message);
    }
    setLoading(false);
  };
  
  return (
    <div className="grid lg:grid-cols-2 gap-6">
      <Card title="Salary Negotiation">
        <div className="grid grid-cols-2 gap-4 mb-4">
          <Input label="Company" value={company} onChange={setCompany} />
          <Input label="Role" value={role} onChange={setRole} />
          <Input label="Location" value={location} onChange={setLocation} />
          <Input label="Experience" value={experience} onChange={setExperience} placeholder="5 years" />
        </div>
        <Input label="Current Offer (optional)" value={offer} onChange={setOffer} placeholder="$150k base + equity" />
        <Button onClick={analyze} loading={loading} className="mt-4">
          💰 Analyze & Strategize
        </Button>
      </Card>
      
      <Card title="Negotiation Strategy">
        {result ? (
          <div className="whitespace-pre-wrap text-sm text-gray-300">{result}</div>
        ) : (
          <div className="flex items-center justify-center h-64 text-gray-600">
            Enter details to get negotiation advice
          </div>
        )}
      </Card>
    </div>
  );
}

function ProgressTab() {
  const [history] = useState([
    { date: '2024-01-10', score: 5.2 },
    { date: '2024-01-12', score: 5.8 },
    { date: '2024-01-15', score: 6.4 },
    { date: '2024-01-18', score: 6.1 },
    { date: '2024-01-20', score: 7.2 },
    { date: '2024-01-22', score: 7.8 },
    { date: '2024-01-25', score: 8.1 },
  ]);
  
  const maxScore = Math.max(...history.map(h => h.score));
  const avgScore = history.reduce((a, h) => a + h.score, 0) / history.length;
  
  return (
    <div className="grid lg:grid-cols-3 gap-6">
      <Card title="Your Progress" className="lg:col-span-2">
        <div className="h-64 flex items-end gap-2">
          {history.map((h, i) => (
            <div key={i} className="flex-1 flex flex-col items-center gap-2">
              <div 
                className="w-full bg-gradient-to-t from-violet-600 to-fuchsia-500 rounded-t-lg transition-all hover:opacity-80"
                style={{ height: `${(h.score / 10) * 100}%` }}
              />
              <span className="text-xs text-gray-500">{h.date.slice(5)}</span>
            </div>
          ))}
        </div>
      </Card>
      
      <div className="space-y-4">
        <Card>
          <div className="text-center">
            <div className="text-4xl font-bold text-violet-400">{avgScore.toFixed(1)}</div>
            <div className="text-gray-400 text-sm">Average Score</div>
          </div>
        </Card>
        
        <Card>
          <div className="text-center">
            <div className="text-4xl font-bold text-green-400">{maxScore.toFixed(1)}</div>
            <div className="text-gray-400 text-sm">Best Score</div>
          </div>
        </Card>
        
        <Card>
          <div className="text-center">
            <div className="text-4xl font-bold text-fuchsia-400">{history.length}</div>
            <div className="text-gray-400 text-sm">Sessions</div>
          </div>
        </Card>
        
        <Card>
          <div className="text-center">
            <div className="text-4xl font-bold text-blue-400">Top 15%</div>
            <div className="text-gray-400 text-sm">Percentile</div>
          </div>
        </Card>
      </div>
    </div>
  );
}

function Card({ title, children, className = '' }) {
  return (
    <div className={`bg-gray-900/40 border border-gray-800 rounded-2xl p-6 ${className}`}>
      {title && <h2 className="text-lg font-semibold mb-4 text-gray-200">{title}</h2>}
      {children}
    </div>
  );
}

function Input({ label, value, onChange, placeholder, className = '' }) {
  return (
    <div className={className}>
      {label && <label className="block text-sm text-gray-400 mb-2">{label}</label>}
      <input
        type="text"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className="w-full px-4 py-3 bg-gray-900 border border-gray-700 rounded-xl focus:outline-none focus:ring-2 focus:ring-violet-500 focus:border-transparent transition"
      />
    </div>
  );
}

function TextArea({ label, value, onChange, placeholder, rows = 4, className = '' }) {
  return (
    <div className={className}>
      {label && <label className="block text-sm text-gray-400 mb-2">{label}</label>}
      <textarea
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        rows={rows}
        className="w-full px-4 py-3 bg-gray-900 border border-gray-700 rounded-xl resize-none focus:outline-none focus:ring-2 focus:ring-violet-500 focus:border-transparent transition"
      />
    </div>
  );
}

function Button({ children, onClick, loading, disabled, className = '' }) {
  return (
    <button
      onClick={onClick}
      disabled={loading || disabled}
      className={`w-full py-3 bg-gradient-to-r from-violet-600 to-fuchsia-600 text-white font-medium rounded-xl hover:opacity-90 disabled:opacity-50 disabled:cursor-not-allowed transition shadow-lg shadow-violet-500/25 ${className}`}
    >
      {loading ? '⏳ Processing...' : children}
    </button>
  );
}

function ScoreBadge({ score }) {
  const color = score >= 8 ? 'from-green-500 to-emerald-500' 
              : score >= 6 ? 'from-yellow-500 to-orange-500' 
              : 'from-red-500 to-pink-500';
  
  return (
    <div className={`px-3 py-1 rounded-full bg-gradient-to-r ${color} text-white text-sm font-bold`}>
      {score.toFixed(1)}
    </div>
  );
}
