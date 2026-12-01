// Press feedback for buttons and links: a short vibration where the browser allows it (Android Chrome;
// iPhone Safari has no web vibration API) and a ripple from the touch point everywhere.
const BUTTONS = 'button, a[href], .chip'
const RIPPLE = '.pillbtn, .btn, .chip, .lk, .src, .skill-orb, .inputbar button, .sayhello, .cbtn, .dlg-close'

export function startHaptics() {
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches

  const onDown = (e) => {
    if (calm || !e.target.closest) return
    const el = e.target.closest(RIPPLE)
    if (!el || el.disabled) return
    const box = el.getBoundingClientRect()
    el.style.setProperty('--rx', `${e.clientX - box.left}px`)
    el.style.setProperty('--ry', `${e.clientY - box.top}px`)
    el.classList.remove('rip')
    void el.offsetWidth // restart the animation
    el.classList.add('rip')
  }
  const onClick = (e) => {
    if (calm || !navigator.vibrate || !e.target.closest) return
    const el = e.target.closest(BUTTONS)
    if (el && !el.disabled) navigator.vibrate(12)
  }
  document.addEventListener('pointerdown', onDown, { passive: true })
  document.addEventListener('click', onClick)
  return () => {
    document.removeEventListener('pointerdown', onDown)
    document.removeEventListener('click', onClick)
  }
}
