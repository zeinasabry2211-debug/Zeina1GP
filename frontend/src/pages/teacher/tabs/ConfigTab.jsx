import { useEffect, useState } from 'react';
import { useEditor, EditorContent } from '@tiptap/react';
import StarterKit from '@tiptap/starter-kit';
import Underline from '@tiptap/extension-underline';
import { api } from '../../../api/client.js';

function EditorToolbar({ editor }) {
  if (!editor) return null;
  const btn = (name, label, onClick) => (
    <button type="button" className="tiptap-bar-btn" data-active={editor.isActive(name)} onClick={onClick}>
      {label}
    </button>
  );
  return (
    <div className="tiptap-toolbar">
      {btn('bold', 'B', () => editor.chain().focus().toggleBold().run())}
      {btn('italic', 'I', () => editor.chain().focus().toggleItalic().run())}
      {btn('underline', 'U', () => editor.chain().focus().toggleUnderline().run())}
      <button
        type="button"
        className="tiptap-bar-btn"
        onClick={() => editor.chain().focus().toggleHeading({ level: 2 }).run()}
        data-active={editor.isActive('heading', { level: 2 })}
      >
        H2
      </button>
      <button
        type="button"
        className="tiptap-bar-btn"
        onClick={() => editor.chain().focus().toggleBulletList().run()}
        data-active={editor.isActive('bulletList')}
      >
        •
      </button>
      <button type="button" className="tiptap-bar-btn" onClick={() => editor.chain().focus().unsetAllMarks().clearNodes().run()}>
        Clear
      </button>
    </div>
  );
}

export default function ConfigTab({ examId, onSaved }) {
  const [exam, setExam] = useState(null);
  const [title, setTitle] = useState('');
  const [personalityWeight, setPersonalityWeight] = useState(0.05);
  const [keywords, setKeywords] = useState([]);
  const [kwText, setKwText] = useState('');
  const [kwWeight, setKwWeight] = useState(1);
  const [msg, setMsg] = useState('');

  const editor = useEditor({
    extensions: [StarterKit, Underline],
    content: '<p></p>',
    editorProps: {
      attributes: { class: 'tiptap-editor-inner' },
    },
  });

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const { data } = await api.get(`/exams/${examId}`);
      if (cancelled) return;
      setExam(data);
      setTitle(data.title);
      setPersonalityWeight(data.personalityWeight ?? 0.05);
      setKeywords(data.keywords || []);
    })();
    return () => {
      cancelled = true;
    };
  }, [examId]);

  useEffect(() => {
    if (!editor || editor.isDestroyed || !exam) return;
    const html = exam.modelAnswerText || '<p></p>';
    editor.commands.setContent(html, false);
  }, [exam, editor]);

  async function save(e) {
    e.preventDefault();
    setMsg('');
    const modelAnswerText = editor?.getHTML() ?? '';
    await api.patch(`/exams/${examId}`, {
      title,
      modelAnswerText,
      personalityWeight: Number(personalityWeight),
      keywords,
    });
    setMsg('Saved.');
    onSaved?.();
  }

  function addKeyword() {
    if (!kwText.trim()) return;
    setKeywords([...keywords, { text: kwText.trim(), weight: Number(kwWeight) || 1 }]);
    setKwText('');
  }

  function removeKeyword(i) {
    setKeywords(keywords.filter((_, idx) => idx !== i));
  }

  if (!exam) return <p className="muted">Loading exam…</p>;

  return (
    <section className="panel stack">
      <h3>Exam configuration</h3>
      <p className="muted small">
        Model answer (gold standard), must-have keywords for OCR/NLP checks, and adaptive personality
        weight (0–100% of max adjustment).
      </p>
      <form onSubmit={save} className="stack">
        <label>
          Title
          <input value={title} onChange={(e) => setTitle(e.target.value)} />
        </label>
        <label>
          Model answer
          <div className="editor-wrap tiptap-wrap">
            <EditorToolbar editor={editor} />
            <EditorContent editor={editor} />
          </div>
        </label>
        <label>
          Personality influence on grade ({Math.round(personalityWeight * 100)}% of model weight cap)
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={personalityWeight}
            onChange={(e) => setPersonalityWeight(Number(e.target.value))}
          />
        </label>
        <div>
          <strong>Must-have keywords</strong>
          <div className="row wrap">
            <input
              placeholder="Keyword or phrase"
              value={kwText}
              onChange={(e) => setKwText(e.target.value)}
            />
            <input
              type="number"
              min={0}
              step={0.5}
              value={kwWeight}
              onChange={(e) => setKwWeight(e.target.value)}
              title="Weight"
              style={{ width: '5rem' }}
            />
            <button type="button" className="btn secondary" onClick={addKeyword}>
              Add
            </button>
          </div>
          <ul className="kw-list">
            {keywords.map((k, i) => (
              <li key={`${k.text}-${i}`} className="row spread">
                <span>
                  {k.text} <span className="muted">(×{k.weight})</span>
                </span>
                <button type="button" className="btn ghost" onClick={() => removeKeyword(i)}>
                  Remove
                </button>
              </li>
            ))}
          </ul>
        </div>
        <button type="submit" className="btn primary">
          Save configuration
        </button>
        {msg && <p className="success">{msg}</p>}
      </form>
    </section>
  );
}
