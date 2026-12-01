// Everything the site says lives here: edit the words, links, colours and numbers in this one file.
export const site = {
  name: 'Faraj Arshad',
  titles: 'Software Engineer | AI/ML | Data Science',
  headline: 'I build AI/ML Products that ship.',
  intro:
    'Forecasting pipelines, LLM apps and full-stack products, from the first dataset to a live deploy. ' +
    'Ask the Assistant anything about my work or scroll down to see the projects.',
  suggestions: ['Does Faraj know Docker?', 'How does Trace avoid Gemini rate limits?', 'How much experience does Faraj have?'],
}

const GH = 'https://github.com/farajarshad01/'

export const projects = [
  {
    id: 'aqi', name: 'AQI Predictor', bg: '#f4e8cf', fg: '#3b2412', accent: '#e8552b',
    title: 'Air quality, forecast 3 days ahead.',
    blurb: 'CatBoost models for 24, 48 and 72 hours, retrained by GitHub Actions, with SHAP explanations on a live dashboard.',
    stats: [['0.70', 'R² at 24h'], ['26', 'Features'], ['3', 'Horizon models']],
    tags: ['CatBoost', 'Hopsworks', 'SHAP', 'Streamlit'],
    links: [{ label: 'Live', href: 'https://aqi-predictor-system.streamlit.app/' }, { label: 'GitHub', href: GH + 'AQI-Predictor' }],
  },
  {
    id: 'trace', name: 'Trace', bg: '#3d63dd', fg: '#ffffff', accent: '#bcd0ff',
    title: 'A job tracker that reads career pages.',
    blurb: 'Hourly monitoring, Gemini extraction, and a transparent weighted score against your resume.',
    stats: [['1h', 'Check cycle'], ['3', 'ATS platforms'], ['20', 'Analyses per run']],
    tags: ['React', 'FastAPI', 'Gemini', 'Supabase'],
    links: [{ label: 'GitHub', href: GH + 'Trace' }],
  },
  {
    id: 'promptify', name: 'Promptify', bg: '#8fa98a', fg: '#142a1b', accent: '#dff0d8',
    title: 'One prompt in, a whole store out.',
    blurb: 'Describe a business in a sentence and get a complete Shopify blueprint, ready to deploy through the GraphQL API.',
    stats: [['1', 'Prompt'], ['3', 'Deploy states'], ['2.5', 'Gemini Flash']],
    tags: ['React', 'FastAPI', 'Supabase', 'Shopify'],
    links: [{ label: 'GitHub', href: GH + 'Promptify' }],
  },
  {
    id: 'socials', name: 'Socials Portfolio', bg: '#1b9ce8', fg: '#ffffff', accent: '#d6f0ff',
    title: 'A portfolio built for a social media management.',
    blurb: "Client galleries, portfolio showcase, and a everything i've done for social media on a single site.",
    stats: [['50+', 'Designs'], ['5', 'Client showcases'], ['5+', 'Testimonials']],
    tags: ['React 19', 'Tailwind v4', 'Framer Motion'],
    links: [{ label: 'Live', href: 'https://portfolio-socials.vercel.app/' }, { label: 'GitHub', href: GH + 'Portfolio-Social-Media-Manager' }],
  },
  {
    id: 'origin', name: 'Origin IV', bg: '#121212', fg: '#ffffff', accent: '#d7263d',
    title: 'A streetwear store with a design studio.',
    blurb: 'Catalog, custom garment builder and commissions, with encrypted sessions and an admin dashboard.',
    stats: [['1', 'Customized Design Page'], ['AES', '256 sessions'], ['5', 'sample products']],
    tags: ['Next.js', 'SQLite', 'bcrypt'],
    links: [{ label: 'Live', href: 'https://origin-iv.vercel.app/' }, { label: 'GitHub', href: GH + 'Origin-IV-Clothing-Store' }],
  },
]

// The footer. The Email and Call buttons open the visitor's mail app and phone dialler; delete a link to remove it.
export const contact = {
  heading: "Let's work together",
  cta: 'Say hello',
  line: 'Open to Associate and Junior level positions for the following roles:',
  roles: ['Software Engineer', 'AI/ML Engineer', 'Python Developer', 'Data Scientist'],
  links: [
    { label: 'Email', href: 'mailto:faraj.arshad01@gmail.com' },
    { label: 'Call', href: 'tel:+923058748258' },
    { label: 'LinkedIn', href: 'https://www.linkedin.com/in/faraj-arshad/' },
    { label: 'GitHub', href: 'https://github.com/farajarshad01' },
  ],
}
