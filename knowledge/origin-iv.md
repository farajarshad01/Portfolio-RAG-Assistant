# Origin IV — Custom Streetwear E-Commerce Platform

**One-line summary:**
A full-stack e-commerce platform, built for a client, for a hand-painted streetwear brand, featuring product browsing, custom garment design, commission requests, shopping cart, checkout, and an administrative dashboard.

**Problem (who has it, why it matters):**
Independent streetwear brands and custom clothing businesses need more than a conventional online store. Customers often want to explore ready-made products while also having the option to request personalized designs. Origin IV addresses this by combining a traditional shopping experience with a dedicated garment customization and commission-request workflow.

**My role:**
Full-stack developer. I built this project for a client (name withheld). I worked on the frontend and backend, building the storefront, product catalog, custom garment design interface, shopping cart, checkout flow, authentication system, database operations, and admin dashboard. I also implemented the session-management and security mechanisms.

**Stack:**
- **Frontend:** Next.js 16, React 19
- **Backend:** Next.js App Router
- **Database:** SQLite, better-sqlite3
- **Authentication:** Cookie-based sessions, bcryptjs
- **Session security:** AES-256 encryption
- **Icons:** Lucide React
- **Deployment:** Vercel demo; Railway recommended for production hosting because of the native SQLite dependency

**Architecture:**
1. The application uses Next.js App Router and React to deliver the storefront, catalog, customizer, authentication, and admin interfaces.
2. The backend handles application operations and database interactions within the Next.js application.
3. SQLite, accessed through better-sqlite3, stores product information, customer accounts, and order-related data.
4. The database is automatically initialized and seeded with sample data on the first application run.
5. User registration and login use bcryptjs for password hashing.
6. Authenticated sessions use cookies with AES-256 encryption to maintain secure user access.
7. The catalog supports product browsing and category-based filtering, while the shopping cart and checkout provide form validation.
8. A custom garment design interface allows customers to specify garment types, materials, colors, reference images, and design notes.
9. An administrative dashboard provides functionality for managing products and orders.

**Key decisions and why:**
1. **Next.js App Router:** I chose Next.js to build the frontend and backend within one application rather than maintaining separate frontend and backend services. This keeps the application architecture relatively straightforward.
2. **SQLite with better-sqlite3:** I used SQLite for lightweight relational data storage without introducing the overhead of managing a separate database server for this project. Automatic database initialization and seeding also simplify local setup.
3. **Custom cookie-based authentication:** Instead of depending on an external authentication provider, I implemented password hashing with bcryptjs and AES-256 encrypted sessions to manage user authentication within the application.
4. **Dedicated garment customizer:** Rather than treating customization as a simple contact form, I created a structured design workflow where customers can select garment attributes, upload references, and provide design instructions.
5. **Railway deployment recommendation:** Because better-sqlite3 relies on native Node.js binaries, I documented Railway as the recommended hosting option, where the application can run in a container environment.

**Results:**
- Built a functional e-commerce storefront with product categorization and filtering.
- Implemented a catalog featuring five sample products across multiple categories.
- Developed a custom garment configuration and commission-request interface.
- Implemented registration, login, password hashing, and encrypted session management.
- Added shopping cart, checkout validation, and an administrative interface for product and order management.
- No verified production user counts, completed transaction figures, conversion rates, or performance benchmarks are currently available.

**What went wrong and how I handled it:**
The main deployment problem came from the database choice. Origin IV stores its data in SQLite through better-sqlite3, a native Node.js module that needs a persistent filesystem. That does not fit serverless platforms such as Vercel and Netlify, so I documented the constraint in the README and recommended a container host (Railway) for production. A demo of the application is also hosted on Vercel.

This was an architectural and deployment constraint that I identified and documented, not a documented production incident.

**What I would do differently:**
- Introduce a more scalable database setup, such as PostgreSQL, if the application grows beyond its initial scope.
- Integrate a proper payment gateway and order-payment verification workflow.
- Add image storage through a dedicated cloud storage service rather than relying on application-level file handling.
- Implement automated tests for authentication, checkout, order creation, and administrative operations.
- Improve order tracking with customer-facing order status updates and notifications.
- Add inventory management and stock availability checks.
- Introduce better logging and monitoring to make debugging and production maintenance easier.

**Links:**
- Repository: https://github.com/farajarshad01/Origin-IV-Clothing-Store
- Live demo: https://origin-iv.vercel.app/
- Technical write-up: not published separately.
