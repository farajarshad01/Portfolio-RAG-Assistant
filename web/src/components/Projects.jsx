import { projects } from '../data.js'

// Each card sticks near the top as you scroll, so the next one slides over it.
export default function Projects() {
  return (
    <section id="projects" className="projects">
      <div className="section-head">
        <h2>Projects I&apos;ve built</h2>
      </div>
      {projects.map((p, i) => (
        <article key={p.id} id={p.id} className="card" style={{ '--c-bg': p.bg, '--c-fg': p.fg, '--c-ac': p.accent, '--i': i }}>
          <header>
            <h3>{p.name}</h3>
            <div className="links">
              {p.links.map((l) => (
                <a key={l.label} className="lk" href={l.href} target="_blank" rel="noreferrer">{l.label} ↗</a>
              ))}
            </div>
          </header>
          <span className="no" aria-hidden="true">{String(i + 1).padStart(2, '0')}</span>
          <h2>{p.title}</h2>
          <p>{p.blurb}</p>
          <dl className="stats">
            {p.stats.map(([value, label]) => (
              <div key={label}><dt>{value}</dt><dd>{label}</dd></div>
            ))}
          </dl>
          <ul className="tags">{p.tags.map((t) => <li key={t}>{t}</li>)}</ul>
        </article>
      ))}
    </section>
  )
}
