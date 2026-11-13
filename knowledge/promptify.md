# Promptify — AI-Powered Shopify Store Generator

**One-line summary:**
A full-stack AI application that turns a natural-language prompt into a structured Shopify store blueprint, including brand identity, products, collections, and store strategy, with the ability to deploy through Shopify's GraphQL API.

**Problem (who has it, why it matters):**
Entrepreneurs and small business owners often face a time-consuming process when setting up an online store. They need to define their brand, plan products, organize collections, and configure their storefront before they can start selling. Promptify addresses this by simplifying the initial store-building process into a single prompt-driven workflow.

**My role:**
Solo Final Year Project. I designed and developed the application end to end, including the React frontend, FastAPI backend, Gemini integration, database operations, authentication, and Shopify API integration. I also built the dashboard, generation workflow, deployment tracking, and demo mode.

**Stack:**
- **Frontend:** React, Vite, Vanilla CSS, Lucide Icons
- **Backend:** Python, FastAPI, Uvicorn
- **AI:** Google Gemini 2.5 Flash, Google GenAI SDK
- **Database:** Supabase, PostgreSQL
- **External integration:** Shopify GraphQL Admin API
- **Authentication:** JWT

**Architecture:**
1. The React frontend provides an authenticated dashboard where users submit prompts and manage their generated store blueprints.
2. Requests are sent to a FastAPI backend, which handles application logic and external integrations.
3. The backend uses Google Gemini 2.5 Flash through the Google GenAI SDK to interpret prompts and generate structured store information.
4. The generated blueprint includes store strategy, brand identity, product information, and collections.
5. Supabase PostgreSQL provides persistent storage for generated blueprints and store history.
6. When a user initiates deployment, the backend communicates with Shopify through its GraphQL Admin API.
7. Store deployment states are tracked as Draft, Deployed, or Failed and reflected in the dashboard.
8. JWT-based authentication protects user access, while demo mode provides mock infrastructure for testing without live API credentials.

**Key decisions and why:**
1. **Gemini for store generation:** Rather than relying on predefined templates, I used an LLM to interpret flexible user prompts and generate contextual store strategies, branding, and product structures.
2. **FastAPI for the backend:** I chose FastAPI to keep AI processing, database operations, authentication, and Shopify integrations separate from the frontend.
3. **Shopify GraphQL API:** Instead of limiting the application to generating store recommendations, I integrated Shopify's API to make the generated blueprint actionable through programmatic deployment.
4. **Supabase PostgreSQL:** Persistent storage allows users to revisit their generated blueprints and track previous store activities instead of losing everything after a session.
5. **Demo mode:** I implemented mock infrastructure so the application could be tested without requiring live third-party API credentials for every development and demonstration session.

**Results:**
- Built a working full-stack application connecting AI-generated store blueprints with Shopify deployment capabilities.
- Implemented prompt-based generation of brand identities, products, collections, and store strategies.
- Added persistent blueprint history, authenticated access, and deployment status tracking.
- No verified production user counts, deployment success rates, response-time benchmarks, or AI accuracy metrics are currently published.

**What went wrong and how I fixed it:**
While processing a user's prompt, every Gemini request kept failing with an error. The cause was a model mismatch: the model named in the code was not the model the request was actually using. Once the code used one consistent model, prompt processing worked.

I also had to connect AI-generated data, database persistence, and Shopify deployment across the layers of the application. Demo mode lets me test the full workflow without live API credentials.

**What I would do differently:**
- Introduce more comprehensive automated tests for AI-generated output and Shopify API operations.
- Implement stronger validation of AI responses before passing data to deployment operations.
- Add retry handling, better error reporting, and safeguards against duplicate deployments.
- Introduce monitoring and analytics to measure generation quality, deployment reliability, and API response times.
- Improve deployment scalability by handling longer-running operations through background jobs.

**Links:**
- Repository: https://github.com/farajarshad01/Promptify
- Live demo: not currently listed in the repository.
- Technical write-up: not published separately.
