"use client";

// Client Component: it needs state (question, answer, loading, error)
// and event handlers (onChange, onSubmit), which only run in the browser.

import { useState, type FormEvent } from "react";
import styles from "./page.module.css";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export default function AskForm() {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!question.trim() || loading) return;

    setLoading(true);
    setAnswer("");
    setError("");

    try {
      const response = await fetch(`${API_URL}/knowledge/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: question.trim() }),
      });

      if (!response.ok) {
        // 503 from our API carries a friendly "detail"; anything else gets a generic message.
        const body = await response.json().catch(() => null);
        const detail = typeof body?.detail === "string" ? body.detail : null;
        throw new Error(detail ?? `The request failed (error ${response.status}). Please try again.`);
      }

      const data: { answer: string } = await response.json();
      setAnswer(data.answer);
    } catch (err) {
      // fetch() throws a TypeError when the API can't be reached at all.
      setError(
        err instanceof TypeError
          ? "Can't reach the knowledge service. Check that the API is running and try again."
          : (err as Error).message,
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <form className={styles.form} onSubmit={handleSubmit}>
        <label htmlFor="question" className={styles.label}>
          Your question
        </label>
        <textarea
          id="question"
          className={styles.input}
          rows={3}
          maxLength={1000}
          placeholder="e.g. Is there a charge for cancelling 12 hours in advance?"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          disabled={loading}
        />
        <button type="submit" className={styles.button} disabled={loading || !question.trim()}>
          {loading ? "Loading…" : "Ask"}
        </button>
      </form>

      <div aria-live="polite">
        {error && (
          <p role="alert" className={styles.error}>
            {error}
          </p>
        )}
        {answer && (
          <section className={styles.answer}>
            <h2 className={styles.answerTitle}>Answer</h2>
            <p className={styles.answerText}>{answer}</p>
          </section>
        )}
      </div>
    </>
  );
}
