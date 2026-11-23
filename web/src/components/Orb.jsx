// Five soft lobes in the project colours; the CSS does the drifting and morphing.
// It stays idle when hovered. `state="thinking"` speeds it up (used by the chat in the next step).
export default function Orb({ size = 200, state = 'idle' }) {
  return (
    <div className="orb" data-state={state} style={{ '--s': `${size}px` }}>
      <i /><i /><i /><i /><i />
    </div>
  )
}
