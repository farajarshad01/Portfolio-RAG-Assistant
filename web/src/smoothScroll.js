import Lenis from 'lenis'

let lenis = null

// Slow, eased page scrolling (wheel and touch). Skipped for people who ask their system to reduce motion.
export function startSmoothScroll() {
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return () => {}
  lenis = new Lenis({ lerp: 0.075, wheelMultiplier: 0.7 })
  let frame = requestAnimationFrame(function loop(time) {
    lenis.raf(time)
    frame = requestAnimationFrame(loop)
  })
  const onClick = (e) => {
    const link = e.target.closest ? e.target.closest('a[href^="#"]') : null
    const id = link ? link.getAttribute('href').slice(1) : ''
    if (id && document.getElementById(id)) {
      e.preventDefault()
      scrollToId(id)
    }
  }
  document.addEventListener('click', onClick)
  return () => {
    cancelAnimationFrame(frame)
    document.removeEventListener('click', onClick)
    lenis.destroy()
    lenis = null
  }
}

export function scrollToId(id) {
  const el = document.getElementById(id)
  if (!el) return
  if (lenis) lenis.scrollTo(el, { duration: 1.8 })
  else el.scrollIntoView({ behavior: 'smooth' })
}

// Freeze page scrolling while a dialog is open (and release it afterwards).
export function lockScroll(locked) {
  if (lenis) {
    if (locked) lenis.stop()
    else lenis.start()
  }
  document.documentElement.style.overflow = locked ? 'hidden' : ''
}
