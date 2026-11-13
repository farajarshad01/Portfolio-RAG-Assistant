# Trace — AI-Powered Job Tracking and Resume Matching Platform

**One-line summary:**
An AI-powered job tracking platform that monitors company career pages, extracts and analyzes new job postings using Google Gemini, compares them against an uploaded resume, and organizes relevant opportunities into a centralized application-tracking dashboard.

**Problem (who has it, why it matters):**
Job seekers applying to multiple companies often struggle to keep track of new opportunities, application statuses, and whether a particular opening actually matches their skills and experience. Manually checking individual company career pages is repetitive and time-consuming. Trace automates career-page monitoring, filters opportunities based on target roles, evaluates job requirements against a candidate's resume, and brings relevant openings into one dashboard.

**My role:**
Solo project. I designed and developed the application end to end, including the React frontend, FastAPI backend, career-page scraping system, Gemini-powered resume and job analysis workflows, resume-to-job matching engine, Supabase integration, and automated monitoring through GitHub Actions. I also worked on API quota management, retry handling, job deduplication, application tracking, and the dashboard experience.

**Stack:**
- **Frontend:** React 19, Vite, CSS
- **Backend:** Python, FastAPI, Uvicorn
- **AI:** Google Gemini, Google GenAI SDK
- **Database:** PostgreSQL, Supabase, SQLAlchemy
- **Authentication and storage:** Supabase Auth, Supabase Storage
- **Web scraping:** Requests, BeautifulSoup
- **Resume processing:** PyMuPDF, python-docx
- **Automation:** GitHub Actions
- **Testing:** Pytest, SQLite (in-memory test database)

**Architecture:**
1. The React frontend provides an authenticated dashboard where users upload their resumes, configure target roles, add company career pages, and manage job applications.
2. The FastAPI backend handles authentication-related operations, resume processing, career-source management, job data, and application workflows.
3. Uploaded resumes are processed into structured candidate information using the AI integration.
4. Dedicated scraping adapters collect job postings from Greenhouse, Lever, Workday, and generic career pages.
5. GitHub Actions runs an automated monitoring workflow every hour, collecting new postings from configured career sources.
6. Google Gemini analyzes job descriptions and extracts structured information, including required skills, preferred skills, experience requirements, education requirements, and role summaries.
7. A separate deterministic matching engine compares extracted job requirements against the candidate's profile and calculates a weighted compatibility score.
8. Relevant opportunities are stored in Supabase PostgreSQL, with duplicate handling, target-role filtering, and analysis-status management.
9. The dashboard presents matched opportunities and allows users to organize applications through a Kanban-style pipeline with status tracking and notes.

**Key decisions and why:**
1. **Separating AI analysis from compatibility scoring:** Rather than asking Gemini to generate an arbitrary match percentage, I implemented a deterministic matching engine. Gemini extracts structured job requirements, while Python calculates compatibility using weighted criteria: skills (45%), role (25%), experience (20%), and education (10%). This makes the scoring logic more transparent and easier to adjust.
2. **Platform-specific scraping adapters:** Different career platforms expose job information differently. I implemented separate scraping approaches for Greenhouse, Lever, and Workday, alongside a generic fallback. This makes the monitoring system easier to extend without forcing every source through the same extraction logic.
3. **GitHub Actions for scheduled monitoring:** Instead of requiring users to manually refresh every company's career page, I used scheduled GitHub Actions workflows to execute the monitoring process hourly. This provides recurring execution without maintaining a continuously running scraping worker.
4. **Supabase and PostgreSQL:** I chose Supabase to handle persistent application data, authentication, and storage while using PostgreSQL for relational data management.
5. **Role-based filtering without AI:** Configurable target roles let the system avoid storing irrelevant openings. The filter is deterministic code (`role_filter.py`) with no AI call, so it costs no quota and behaves the same every time. A job title matches a role when every specific word of the role appears in the title, ignoring seniority and filler words and unifying common spellings such as Front-end and Frontend, and when it is the same kind of job (a Data Engineer is not a Data Analyst). This reduces unnecessary AI processing and keeps the dashboard focused.
6. **Gemini request budgeting:** Since AI API usage is subject to rate limits and quotas, I introduced configurable request intervals, per-run analysis limits, retries, and fallback model support to make background processing more controlled.
7. **Offline testing:** I designed the backend test suite to use an in-memory SQLite database and a mocked Gemini client, allowing core functionality to be tested without consuming real API calls or modifying production data.

**Results:**
- Implemented automated career-page monitoring on an hourly schedule.
- Supports three dedicated ATS platforms (Greenhouse, Lever, and Workday), plus a generic career-page fallback.
- Configured a default maximum of 20 Gemini job analyses per hourly monitoring run.
- Implemented weighted resume-to-job matching across four dimensions: skills, role, experience, and education.
- Integrated resume processing, structured job analysis, duplicate handling, target-role filtering, and application tracking.
- Implemented configurable AI request pacing, up to three retries per call, and fallback model support.
- No verified production user counts, job-matching accuracy benchmarks, or deployment success metrics are currently available.

**What went wrong and how I fixed it:**

*Problem 1: Gemini rate limiting (429 and 503 errors) during hourly runs.*
In the earlier implementation, job postings were analyzed immediately inside the scraping loop. When a career page contained hundreds of listings, the system produced a burst of AI requests, resulting in 429 and 503 errors. Failed analyses also stayed in the backlog and were retried on every hourly run, consuming even more API quota.

I reworked the monitoring into two separate phases, scraping and then AI analysis (in `worker/monitor.py`), and added:
- A configurable delay between Gemini calls (`GEMINI_MIN_INTERVAL_SECONDS`, default 6 seconds, about 10 requests per minute).
- A hard per-run analysis budget (`MAX_ANALYSES_PER_RUN`, default 20). Remaining jobs wait for the next run.
- A circuit breaker that stops the analysis phase after repeated overload errors (`BREAKER_THRESHOLD = 2`).
- Retries with backoff (`GEMINI_MAX_RETRIES`, default 3) and a fallback model in a separate quota bucket (`GEMINI_FALLBACK_MODEL`).
- Failure-state tracking, with a `--retry-failed` option to re-queue failed jobs deliberately.
- Prioritization of relevant and newer jobs, and reuse of existing analyses for duplicate postings.

I verified the behavior with tests in `tests/test_worker.py`: sustained overload trips the breaker after 2 calls instead of hammering the API 100 times, and a single transient error does not trip it.

*Problem 2: Match scores clustered in a narrow range.*
Initially, some matching dimensions used hardcoded scores, which produced artificially narrow score ranges. I replaced those constants with calculations based on the actual candidate and job data, added skill-name normalization, and excluded unavailable location information instead of assigning it an arbitrary score.

**What I would do differently:**
- Introduce a dedicated background task queue for more scalable job monitoring and AI processing.
- Expand scraping coverage to additional ATS platforms and company-specific career portals.
- Improve matching quality through a larger evaluation dataset and human-verified relevance labels.
- Add historical analytics to track matching performance and application conversion rates.
- Introduce more comprehensive integration tests for scraping adapters and external API failures.
- Add email or browser notifications for newly discovered high-match opportunities.
- Implement more detailed monitoring for scraping failures, API usage, and analysis latency.

**Links:**
- Repository: https://github.com/farajarshad01/Trace
- Live demo: not currently listed in the repository.
- Technical write-up: not published separately.
