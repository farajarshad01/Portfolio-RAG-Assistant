import Orb from './Orb.jsx'
import { site } from '../data.js'

export default function Landing({ theme, onToggleTheme }) {
  const next = theme === 'dark' ? 'light' : 'dark'
  return (
    <section id="top" className="hero">
      <nav className="topnav">
        <a className="pillbtn" href="#projects">Projects</a>
        <a className="pillbtn" href="#skills">Skills</a>
        <a className="pillbtn solid" href="#contact">Contact</a>
        <button className="pillbtn round" onClick={onToggleTheme} aria-label={`Switch to ${next} mode`}>
          {theme === 'dark' ? '☀' : '☾'}
        </button>
      </nav>
      <div className="hero-body">
        <div className="hero-text">
          <p className="name">{site.name}</p>
          <p className="kicker">{site.titles}</p>
          <h1>{site.headline}</h1>
          <p className="lede">{site.intro}</p>
          <div className="actions">
            <a className="btn light" href="#projects">See the projects ↓</a>
            <a className="btn ink" href="#assistant"><Orb size={22} /> Ask my assistant</a>
          </div>
        </div>
        <Orb size={430} />
      </div>
    </section>
  )
}
