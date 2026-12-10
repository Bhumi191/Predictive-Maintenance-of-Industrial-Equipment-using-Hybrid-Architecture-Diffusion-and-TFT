// Educational diagrams: illustrative, not measured sensor values or exact physical probe coordinates.
const groups = [
  ['Temperature','s1, s2, s3, s4','Air and gas temperatures at engine stations.'],
  ['Pressure','s5, s6, s7, s11','Inlet, bypass and compressor outlet pressure.'],
  ['Rotational speed','s8, s9, s13, s14, s18, s19','Actual, corrected and demanded speed variables.'],
  ['Fuel and ratios','s10, s12, s15, s16','Engine pressure ratio, fuel flow to pressure, bypass and fuel-to-air ratios.'],
  ['Bleed and cooling','s17, s20, s21','Bleed air enthalpy and turbine cooling airflow.'],
]
export function SensorLearningDiagrams() {
  return <section className="space-y-5" aria-label="Sensor learning diagrams">
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <h2 className="font-display text-xl font-bold text-slate-900">How Sensors Relate to the Engine</h2>
      <p className="mt-2 text-sm leading-6 text-slate-600">Aircraft engine sensors monitor temperature, pressure, rotational speed, fuel-related measurements and airflow across different components. These measurements help us study degradation patterns and estimate Remaining Useful Life (RUL).</p>
      <figure className="mt-5 overflow-hidden rounded-xl border border-slate-200 bg-white p-3 sm:p-5">
        <img src={import.meta.env.BASE_URL + 'glossary/engine-reference.jpg'} alt="Aircraft turbofan engine reference illustration" className="mx-auto block h-auto max-h-[620px] w-full object-contain" loading="lazy" />
        <figcaption className="mt-3 text-center text-xs leading-5 text-slate-500">Turbofan engine reference illustration. The sensor groups below describe C-MAPSS measurements, not exact physical probe positions. Original image labels and credits are retained.</figcaption>
      </figure>
      <div className="mt-4 grid gap-3 sm:grid-cols-2 xl:grid-cols-3">{groups.map(([title,ids,description])=><div key={title} className="rounded-xl bg-slate-50 p-4"><h3 className="font-semibold text-slate-900">{title}</h3><p className="mt-1 text-xs font-semibold text-teal-700">{ids}</p><p className="mt-2 text-sm text-slate-600">{description}</p></div>)}</div>
    </div>
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <h2 className="font-display text-xl font-bold text-slate-900">What is a sensor sequence?</h2>
      <p className="mt-2 text-sm leading-6 text-slate-600">A sensor sequence is an ordered set of readings from the same engine over consecutive operating cycles. Each cycle contains 14 selected sensor features in our FD001 and FD002 model inputs.</p>
      <div className="mt-4 overflow-x-auto rounded-xl border border-slate-100 bg-slate-50 p-3">
        <svg viewBox="0 0 780 330" role="img" aria-label="Thirty time steps by fourteen sensor features, with the last fifteen time steps highlighted for short TFT" className="w-full min-w-[600px]">
          <text x="96" y="23" fontSize="14" fontWeight="700" fill="#153d5d">One original engine · one 30-cycle window</text>
          {Array.from({length:14},(_,r)=><g key={r}><text x="86" y={55+r*14} fontSize="10" fill="#475569" textAnchor="end">{['s2','s3','s4','s7','s8','s9','s11','s12','s13','s14','s15','s17','s20','s21'][r]}</text>{Array.from({length:30},(_,c)=><rect key={c} x={96+c*21} y={44+r*14} width="18" height="11" rx="2" fill={c<15?'#bfdbfe':'#5eead4'}/>)}</g>)}
          {[0,4,9,14,15,19,24,29].map(c=><text key={c} x={105+c*21} y="252" fontSize="10" fill="#475569" textAnchor="middle">{c+1}</text>)}
          <path d="M96 263 V272 H723 V263" fill="none" stroke="#2563eb" strokeWidth="2"/><text x="409" y="288" fontSize="12" fontWeight="600" textAnchor="middle" fill="#1d4ed8">Long TFT: 30 cycles × 14 features</text>
          <path d="M411 294 V303 H723 V294" fill="none" stroke="#0d9488" strokeWidth="2"/><text x="567" y="321" fontSize="12" fontWeight="600" textAnchor="middle" fill="#0f766e">Short TFT: last 15 × 14</text>
        </svg>
      </div>
      <p className="mt-2 text-xs text-slate-500">Each square represents one sensor reading; colors indicate window membership, not real measured values. Actual model arrays use time steps as rows and features as columns.</p>
      <div className="mt-4 grid gap-3 md:grid-cols-2"><div className="rounded-xl bg-slate-50 p-4"><h3 className="font-semibold text-slate-900">Original sequence</h3><p className="mt-2 text-sm text-slate-600">A window extracted from consecutive real benchmark records of one engine. With stride one, cycles 1–30 and 2–31 form two overlapping windows.</p></div><div className="rounded-xl bg-slate-50 p-4"><h3 className="font-semibold text-slate-900">Synthetic sequence</h3><p className="mt-2 text-sm text-slate-600">An artificial 30 × 14 window generated through the diffusion experiment for augmented training. It is not a new complete engine and is not a real monitoring record.</p></div></div>
      <p className="mt-4 text-sm leading-6 text-slate-600">The router selects the short, long or both TFT branches. The RUL prediction refers to the final cycle of the input window.</p>
    </div>
  </section>
}
