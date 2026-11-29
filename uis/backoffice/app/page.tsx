// Server Component (the default): it only renders static text, so no
// JavaScript for it is sent to the browser. The interactive part lives in
// AskForm, which is a Client Component.

import AskForm from "./ask-form";
import styles from "./page.module.css";

export default function Home() {
  return (
    <main className={styles.main}>
      <header>
        <h1 className={styles.title}>HealthCore Knowledge Assistant</h1>
        <p className={styles.subtitle}>
          Ask about insurance coverage, appointments and cancellations, referrals or the new patient
          checklist. Answers come only from HealthCore policies.
        </p>
      </header>
      <AskForm />
    </main>
  );
}
