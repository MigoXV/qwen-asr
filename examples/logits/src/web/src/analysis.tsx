import { useState } from 'react';

type Both<T> = [T, T];
type Distribution = {
  entropy_baseline: number; entropy_contextual: number; delta_entropy: number; js: number; tv: number;
};
export type Summary = Distribution & { positions: number; information: Both<number> };
export type Corpus = Summary & {
  samples: number; bits_per_token: Both<number>; mean_top10_mass: Both<number>;
  path_changes?: { less: number; more: number; stable: number };
};
export type SampleDistribution = Summary & { top10_mass: Both<number> };
type Sentence = { text: string; tokens: number; logp: Both<number>; p: Both<number>; ranks: Both<number | null> };
type Lexeme = { id: number; text: string; p: Both<number>; ranks: Both<number>; top: Both<boolean> };
type Position = Distribution & {
  prefix: string; target: number; rows: Lexeme[]; information: Both<number>; top10_mass: Both<number>;
};
export type Detail = {
  path: 'reference' | 'baseline'; summary: Summary; steps: Position[];
  sentences: Distribution & {
    rows: Sentence[]; top10_mass: Both<number>; union_mass: Both<number>; other_mass: Both<number>;
    pool_size: number; beam_width: number;
  };
};

export const signed = (value: number, digits = 3) => {
  if (Math.abs(value) < 0.5 * 10 ** -digits) return (0).toFixed(digits);
  return `${value > 0 ? '+' : ''}${value.toFixed(digits)}`;
};

export function probability(p: number) {
  if (p > 0 && p < 0.0001) return `${(100 * p).toExponential(2)}%`;
  return `${(100 * p).toFixed(3)}%`;
}

const difference = (p: Both<number>) => {
  const change = 100 * (p[1] - p[0]);
  return change && Math.abs(change) < 0.001 ? `${change > 0 ? '+' : ''}${change.toExponential(2)} pp` : `${signed(change)} pp`;
};
const two = (values: Both<number>, format: (value: number) => string) => `${format(values[0])} → ${format(values[1])}`;
const fixed = (value: number) => value.toFixed(3);
const labels = ['空上下文', '术语上下文'] as const;
const tokenName = (text: string, id: number) => text.trim() ? text
  : text.includes('\n') ? `〈换行 #${id}〉` : text ? `〈空白 #${id}〉` : `#${id}`;
const direction = (change: number) => Math.abs(change) < 0.001 ? '基本持平' : change < 0
  ? `下降 ${Math.abs(change).toFixed(3)} bit` : `上升 ${change.toFixed(3)} bit`;

export function CorpusSummary({data}: {data: Corpus}) {
  return <section className="distribution-section" aria-labelledby="distribution-heading">
    <div className="section-heading"><div><h2 id="distribution-heading">概率与信息量总览</h2>
      <p>{data.samples} 条录音，共 {data.positions} 个参考 token 位置，计入每条录音的结束符。</p></div></div>
    <dl className="distribution-stats">
      <div><dt>整句 Top 10 平均概率质量</dt><dd>{two(data.mean_top10_mass, probability)}</dd><small>{difference(data.mean_top10_mass)} · 对各录音等权平均</small></div>
      <div><dt>参考总信息量</dt><dd>{two(data.information, fixed)} bit</dd><small>每 token {two(data.bits_per_token, fixed)} bit</small></div>
      <div><dt>平均预测熵</dt><dd>{two([data.entropy_baseline, data.entropy_contextual], fixed)} bit</dd><small>按参考 token 位置加权</small></div>
      <div><dt>平均分布移动</dt><dd>JS {fixed(data.js)} bit · TV {fixed(data.tv)}</dd><small>两组在同一参考前缀下的全词表分布</small></div>
    </dl>
    {data.path_changes && <p className="table-note distribution-conclusion">
      参考总信息量{direction(data.information[1] - data.information[0])}。
      {data.path_changes.less} 条参考转写的信息量下降，{data.path_changes.stable} 条基本持平，{data.path_changes.more} 条上升。
    </p>}
    <details className="method"><summary>指标解读</summary><div>
      <p>熵衡量下一 token 的整体不确定性，JS 散度和 TV 距离衡量两种上下文让分布移动了多少。参考信息量是参考 token 的 −log₂ p 之和，越低表示模型为这条参考转写分配的概率越高。结合参考信息量和术语命中解读熵的变化。</p>
    </div></details>
  </section>;
}

function RankChoice({value, onChange, label}: {value: number; onChange: (index: number) => void; label: string}) {
  return <label className="filter">{label}
    <select value={value} onChange={event => onChange(Number(event.target.value))}>
      <option value={0}>空上下文 Top 10</option><option value={1}>术语上下文 Top 10</option><option value={2}>两组候选并集</option>
    </select>
  </label>;
}

function SentenceTable({data}: {data: Detail['sentences']}) {
  const [order, setOrder] = useState(2);
  const rows = order === 2 ? data.rows : data.rows.filter(row => row.ranks[order] != null)
    .sort((a, b) => a.ranks[order]! - b.ranks[order]!);
  return <section className="distribution-section" id="sentence-candidates">
    <div className="section-heading"><div><h2>整句 Top 10 候选</h2>
      <p>两组各自束搜索，共收集 {data.pool_size} 个不同文本。各候选用统一 token 路径计入句末结束符后重新评分。</p></div>
      <RankChoice label="榜单" value={order} onChange={setOrder}/></div>
    <dl className="distribution-stats sentence-stats">
      <div><dt>各自 Top 10 总概率</dt><dd>{two(data.top10_mass, probability)}</dd></div>
      <div><dt>共同候选集合概率</dt><dd>{two(data.union_mass, probability)}</dd></div>
      <div><dt>其他生成序列</dt><dd>{two(data.other_mass, probability)}</dd></div>
      <div><dt>整句分布移动</dt><dd>JS {fixed(data.js)} bit · TV {fixed(data.tv)}</dd><small>按候选并集与其他序列分桶</small></div>
    </dl>
    <div className="table-scroll"><table className="score-table">
      <thead><tr><th>候选转写</th><th>空上下文排名 · 概率</th><th>术语上下文排名 · 概率</th><th>概率变化</th></tr></thead>
      <tbody>{rows.map(row => <tr key={row.text}>
        <th scope="row">{row.text || '（空转写）'}</th>
        {row.p.map((p, i) => <td key={i}><strong>{row.ranks[i] ? `#${row.ranks[i]}` : '未入榜'}</strong> · {probability(p)}
          <small>ln p {fixed(row.logp[i])}</small></td>)}
        <td>{difference(row.p)}</td>
      </tr>)}</tbody>
    </table></div>
    <p className="table-note">pp 为百分点，ln p 为整句累计自然对数概率。排名取自有限束宽发现的候选。每行在两组都有同一路径评分。</p>
  </section>;
}

function PositionTimeline({data, index, setIndex}: {data: Detail; index: number; setIndex: (index: number) => void}) {
  const [metric, setMetric] = useState<'entropy' | 'information' | 'js'>('entropy');
  const raw = data.steps.map(step => metric === 'entropy' ? step.delta_entropy : metric === 'js' ? step.js : step.information[1] - step.information[0]);
  const scale = Math.max(...raw.map(Math.abs), 1e-9);
  return <div className="timeline-group">
    <label className="filter">走势指标 <select value={metric} onChange={event => {
      const next = event.target.value;
      if (next === 'entropy' || next === 'information' || next === 'js') setMetric(next);
    }}><option value="entropy">熵变化</option><option value="js">JS 散度</option><option value="information">参考路径信息量变化</option></select></label>
    <div className="timeline" aria-label="按 token 顺序查看分布指标">
      {raw.map((value, i) => <button key={i} className="timeline-step" type="button"
        tabIndex={i === index ? 0 : -1} aria-pressed={i === index}
        aria-label={`第 ${i + 1} 步 ${signed(value)} bit`} onClick={() => setIndex(i)}
        onKeyDown={event => {
          if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
          event.preventDefault();
          const next = i + (event.key === 'ArrowLeft' ? -1 : 1);
          if (next < 0 || next >= raw.length) return;
          setIndex(next);
          event.currentTarget.parentElement?.querySelectorAll('button')[next]?.focus();
        }}>
        <i className={value < 0 ? 'negative' : ''} style={{height: `${Math.max(2, 45 * Math.abs(value) / scale)}%`}}/>
      </button>)}
    </div>
  </div>;
}

function TokenDistribution({data}: {data: Detail}) {
  const [index, setIndex] = useState(() => data.steps.reduce((best, row, i) => row.js > data.steps[best].js ? i : best, 0));
  const [order, setOrder] = useState(2);
  const step = data.steps[index];
  const rows = order === 2 ? step.rows : step.rows.filter(row => row.top[order]).sort((a, b) => a.ranks[order] - b.ranks[order]);
  const target = step.rows.find(row => row.id === step.target)!;
  return <section className="distribution-section" id="token-candidates">
    <div className="section-heading"><div><h2>逐 token 的 Top 10 与分布变化</h2>
      <p>{data.path === 'reference' ? '人工参考转写' : '空上下文贪心转写'}提供两组共同的前缀。所有 {data.steps.length} 个位置均可查看，含结束符。</p></div></div>
    <dl className="distribution-stats">
      <div><dt>全句路径信息量</dt><dd>{two(data.summary.information, fixed)} bit</dd><small>由逐位置探针汇总</small></div>
      <div><dt>平均预测熵变化</dt><dd>{signed(data.summary.delta_entropy)} bit</dd></div>
      <div><dt>平均 JS 散度</dt><dd>{fixed(data.summary.js)} bit</dd></div>
      <div><dt>平均 TV 距离</dt><dd>{fixed(data.summary.tv)}</dd></div>
    </dl>
    <p className="table-note distribution-conclusion">
      这条{data.path === 'reference' ? '参考转写' : '对照路径'}的信息量{direction(data.summary.information[1] - data.summary.information[0])}。
      下一 token 的平均预测熵{direction(data.summary.delta_entropy)}。
    </p>
    <PositionTimeline data={data} index={index} setIndex={setIndex}/>
    <div className="distribution-controls">
      <label className="filter">Token 位置 <select value={index} onChange={event => setIndex(Number(event.target.value))}>
        {data.steps.map((item, i) => <option key={i} value={i}>第 {i + 1} 步 · {tokenName(item.rows.find(row => row.id === item.target)?.text ?? '', item.target)}</option>)}
      </select></label>
      <RankChoice label="候选" value={order} onChange={setOrder}/>
    </div>
    <div className="position-context">
      <p><strong>共同前缀</strong> {step.prefix || '（起始位置）'}</p>
      <p><strong>路径 token</strong> {tokenName(target.text, target.id)} · {two(target.p, probability)} · 第 {target.ranks[0]} → {target.ranks[1]} 位</p>
      <p>熵 {two([step.entropy_baseline, step.entropy_contextual], fixed)} bit
        {' · '}JS {fixed(step.js)} bit · TV {fixed(step.tv)} · 路径 token 信息量 {two(step.information, fixed)} bit</p>
      <p>各自 Top 10 概率质量 {two(step.top10_mass, probability)} · 尾部 {two([Math.max(0, 1 - step.top10_mass[0]), Math.max(0, 1 - step.top10_mass[1])], probability)}</p>
    </div>
    <div className="table-scroll"><table className="score-table">
      <thead><tr><th>Token</th><th>空上下文排名 · 概率</th><th>术语上下文排名 · 概率</th><th>概率变化</th></tr></thead>
      <tbody>{rows.map(row => <tr key={row.id} className={row.id === step.target ? 'target-row' : undefined}>
        <th scope="row">{tokenName(row.text, row.id)}{row.id === step.target && <small>路径 token</small>}</th>
        {row.p.map((p, i) => <td key={i}>#{row.ranks[i]} · {probability(p)}</td>)}
        <td>{difference(row.p)}</td>
      </tr>)}</tbody>
    </table></div>
  </section>;
}

export function DetailedAnalysis({data}: {data: Detail}) {
  return <>
    <nav className="analysis-nav" aria-label="概率分析导航"><a href="#sentence-candidates">整句 Top 10</a><a href="#token-candidates">逐 token 分布</a></nav>
    <SentenceTable data={data.sentences}/>
    <TokenDistribution data={data}/>
  </>;
}

type PathStep = { selected: number; candidates: {id: number; text: string; probability: number; rank: number}[] };
export function GeneratedPaths({paths}: {paths: Both<PathStep[]>}) {
  const [condition, setCondition] = useState(0);
  const [position, setPosition] = useState(0);
  const items = paths[condition];
  const step = items[position];
  return <details className="method generated-paths">
    <summary>查看两组各自的生成路径</summary>
    <div>
      <div className="distribution-controls">
        <label className="filter">实际生成路径 <select value={condition} onChange={event => {setCondition(Number(event.target.value)); setPosition(0);}}>
          {labels.map((label, i) => <option value={i} key={label}>{label}</option>)}
        </select></label>
        <label className="filter">Token 位置 <select value={position} onChange={event => setPosition(Number(event.target.value))}>
          {items.map((item, i) => <option value={i} key={i}>第 {i + 1} 步 · {tokenName(item.candidates.find(candidate => candidate.id === item.selected)?.text ?? '', item.selected)}</option>)}
        </select></label>
      </div>
      {step && <table><thead><tr><th>排名</th><th>Token</th><th>概率</th></tr></thead><tbody>{step.candidates.map(row => <tr key={row.id}>
        <td>{row.rank}</td><th scope="row">{tokenName(row.text, row.id)}</th><td>{probability(row.probability)}</td>
      </tr>)}</tbody></table>}
    </div>
  </details>;
}
