import { useEffect, useRef, useState, type FormEvent } from 'react';
import { createRoot } from 'react-dom/client';
import { CorpusSummary, DetailedAnalysis, GeneratedPaths, probability, signed, type Corpus, type Detail, type SampleDistribution } from './analysis';
import './tokens.css';
import './styles.css';

type Token = { id: number; text: string; rank: number; probability: number; logprob: number };
type Step = { selected: number; logprob: number; rank: number; candidates: Token[] };
type Pair = { baseline: Step; contextual: Step };
type TermScore = { term: string; prefix: string; logprob: number; steps: Step[] };
type Result = {
  baseline: { text: string; steps: Step[] };
  contextual: { text: string; steps: Step[] };
  paired_steps: Pair[];
  term_score?: { baseline: TermScore; contextual: TermScore };
  detail?: Detail;
};
type Outcome = { edits: number; hit: boolean | null; inserts: string[] };
type Screening = { term_p?: [number, number]; term_gain_bits?: number; reference_gain_bits: number };
type Sample = {
  id: string; duration: number; target: string | null; error?: string;
  metrics?: { reference_length: number; baseline: Outcome; contextual: Outcome };
  reference: string; result?: Result;
  distribution?: SampleDistribution;
  rank?: number;
  screening?: Screening;
  highlight_reasons?: string[];
};
type Totals = { cer: number | null; hits: number; insertions: number };
type ReportSummary = {
  complete: number; total: number; targets: number; controls: number;
  improved: number; unchanged: number; regressed: number;
  baseline: Totals; contextual: Totals;
};
type Report = {
  dataset: string; revision: string; created_at: string; context: string; terms: string[];
  runtime: { model: string; vllm: string; dtype: string; logprobs: string };
  probability_example: { id: string; term: string; token: string; before: number; after: number; delta_logprob: number } | null;
  samples: Sample[];
  distribution_summary?: Corpus;
  summary: ReportSummary;
  has_highlights?: boolean;
  screening_summary?: ReportSummary & {term_corrections: number; term_regressions: number};
  ranking_metric?: 'term_probability_delta';
};

const pct = (value: number | null, places = 1) => value == null ? '—' : `${(value * 100).toFixed(places)}%`;
const probabilityLabel = (value: number) => value > 0 && value < 0.00001 ? `${(value * 100).toExponential(2)}%` : pct(value, 3);
const delta = (value: number, places = 2) => `${value > 0 ? '+' : ''}${value.toFixed(places)}`;
const termProbabilityGain = (score?: Screening) => score?.term_p ? 100 * (score.term_p[1] - score.term_p[0]) : null;
const gainLabel = (score?: Screening) => {
  const gain = termProbabilityGain(score);
  return gain == null ? '—' : `${delta(gain, 2)} pp`;
};
const numberOf = (id: string) => id.replace('sample-', '');
const defaultDomain = '这是电力电子领域的语音。请按实际听到的内容转写，以下术语仅用于识别参考。';
const defaultTerms = '维也纳整流器、米勒钳位、纳米晶磁芯、同步整流';

async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(typeof payload.detail === 'string' ? payload.detail : '请求参数有误，请检查输入。');
  }
  return payload as T;
}

function useApi<T>(path: string) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState('');
  useEffect(() => {
    const request = new AbortController();
    api<T>(path, { signal: request.signal }).then(setData).catch((err: Error) => {
      if (err.name !== 'AbortError') setError(err.message);
    });
    return () => request.abort();
  }, [path]);
  return { data, error };
}

function Header({live}: {live: boolean}) {
  return <header className="header">
    <div className="header-inner">
      <a className="wordmark" href="/"><span className="mark" aria-hidden="true"><i/><i/><i/><i/></span>语音识别实验室</a>
      <nav aria-label="主导航">
        <a aria-current={!live ? 'page' : undefined} href="/">实验总览</a>
        <a aria-current={live ? 'page' : undefined} href="/compare">现场对照</a>
      </nav>
    </div>
  </header>;
}

function Title({title, description, action}: {title: string; description: string; action?: boolean}) {
  return <div className="page-title">
    <div><p className="eyebrow">电力电子 <span>·</span> Qwen3-ASR-1.7B</p><h1>{title}</h1><p>{description}</p></div>
    {action && <a className="button primary" href="/compare">打开现场对照 <span aria-hidden="true">↗</span></a>}
  </div>;
}

function Loading({error}: {error: string}) {
  return error
    ? <div className="notice error" role="alert">{error} <button type="button" onClick={() => location.reload()}>重试</button></div>
    : <p className="notice" role="status">正在读取预计算结果…</p>;
}

function Metric({label, before, after, note}: {label: string; before: string; after: string; note: string}) {
  return <div className="metric">
    <span>{label}</span><strong>{before} <span aria-label="变为">→</span> {after}</strong><small>{note}</small>
  </div>;
}

function sampleOutcome(sample: Sample) {
  if (!sample.metrics) return '运行失败';
  const {baseline, contextual} = sample.metrics;
  if (sample.target && baseline.hit !== contextual.hit) return contextual.hit ? '术语纠正' : '术语退化';
  if (!sample.target && contextual.inserts.length > baseline.inserts.length) return '误插入';
  if (baseline.edits === contextual.edits) return '持平';
  return contextual.edits < baseline.edits ? '字符错误减少' : '字符错误增加';
}

function ReportPage() {
  const {data: report, error} = useApi<Report>('/api/report');
  const [filter, setFilter] = useState('all');
  const ranked = report?.ranking_metric === 'term_probability_delta';
  const s = ranked ? report?.screening_summary : report?.summary;
  const terms = report?.terms ?? [];
  const corrected = report?.samples.filter(row => row.metrics?.baseline.hit === false && row.metrics.contextual.hit === true).length;
  const showDistributionColumns = !ranked && !!report?.distribution_summary;
  return <main className="workspace">
    <Title title={ranked ? `术语概率增幅 Top ${report.samples.length}` : '电力电子术语识别报告'}
      description={ranked ? `在全量验证集中按目标术语概率的百分点增幅从高到低排列，展示前 ${report.samples.length} 条录音。` : '同一录音，分别使用空上下文和电力电子术语上下文转写，比较识别结果与候选概率。'} action/>
    {!report || !s ? <Loading error={error}/> : <>
      <div className="metadata"><span className="cached"><i/>预计算报告</span><span>{s.complete} / {s.total} 条{ranked ? '已筛选' : '已完成'}</span><span>{new Date(report.created_at).toLocaleDateString('zh-CN')}</span></div>
      {report.has_highlights && !ranked && <section className="spotlight">
        <div><p className="eyebrow">全量验证集筛选</p><p>查看加上下文后变化最明显的真实转写纠正。</p></div>
        <a href="/highlights">打开重点案例 ↗</a>
      </section>}
      <section className="metrics" aria-label="实验指标">
        <Metric label={ranked ? '全量术语命中' : '目标术语命中'} before={`${s.baseline.hits}/${s.targets}`} after={`${s.contextual.hits}/${s.targets}`} note="含目标术语的录音"/>
        <Metric label={ranked ? '全量字符错误率' : '字符错误率'} before={pct(s.baseline.cer, 2)} after={pct(s.contextual.cer, 2)} note={s.baseline.cer != null && s.contextual.cer != null ? `${delta((s.contextual.cer - s.baseline.cer) * 100)} 个百分点` : '按参考转写比较'}/>
        {ranked && report.screening_summary
          ? <div className="metric"><span>入选演示样本</span><strong>{report.samples.length}</strong><small>其中 {corrected} 条转写从未命中到命中</small></div>
          : <Metric label="对照样本误插入" before={`${s.baseline.insertions}/${s.controls}`} after={`${s.contextual.insertions}/${s.controls}`} note="录音中未出现词表术语"/>}
      </section>
      {!ranked && (report.distribution_summary ? <CorpusSummary data={report.distribution_summary}/> : report.probability_example && <section className="spotlight" aria-label="概率变化示例">
        <div>
          <p className="eyebrow">概率变化示例</p>
          <p>「{report.probability_example.term}」中的「{report.probability_example.token}」</p>
        </div>
        <strong>{pct(report.probability_example.before, 2)} → {pct(report.probability_example.after, 2)}</strong>
        <a href={`/samples/${report.probability_example.id}`}>查看候选概率 ↗</a>
      </section>)}
      <section aria-labelledby="samples-heading">
        <div className="section-heading">
          <div><h2 id="samples-heading">{ranked ? '术语概率增幅排名' : '样本明细'}</h2>
            <p>{ranked ? '概率为同一参考前缀下完整术语的联合概率，pp 表示百分点。' : `按字符错误数统计，改善 ${s.improved} 条 · 持平 ${s.unchanged} 条 · 退化 ${s.regressed} 条`}</p></div>
          {!ranked && <label className="filter">筛选 <select value={filter} onChange={event => setFilter(event.target.value)}>
            <option value="all">全部样本</option><option value="target">术语样本</option><option value="control">对照样本</option>
          </select></label>}
        </div>
        <div className="table-scroll"><table className={report.distribution_summary ? 'distribution-table' : undefined}><thead><tr>
          <th scope="col">{ranked ? '排名' : '样本'}</th><th scope="col">目标术语</th>
          {ranked && <><th scope="col">术语概率</th><th scope="col">增幅 ↓</th></>}
          <th scope="col">命中变化</th>
          {showDistributionColumns && <>
            <th scope="col">整句 Top 10 总概率</th><th scope="col">平均 Δ熵</th><th scope="col">平均 JS</th><th scope="col">平均 TV</th><th scope="col">总信息量变化</th>
          </>}
          <th scope="col">详情</th>
        </tr></thead><tbody>
          {report.samples.filter(row => filter === 'all' || (filter === 'target' ? !!row.target : !row.target)).map(row => {
            const score = (outcome?: Outcome) => outcome ? row.target ? (outcome.hit ? '命中' : '未命中') : (outcome.inserts.length ? '有误插入' : '无误插入') : '—';
            return <tr key={row.id}><td className="numbers">{ranked ? row.rank : numberOf(row.id)}</td><th scope="row">{row.target || '对照样本'}</th>
              {ranked && <>
                <td>{row.screening?.term_p ? `${probability(row.screening.term_p[0])} → ${probability(row.screening.term_p[1])}` : '—'}</td>
                <td>{gainLabel(row.screening)}</td>
              </>}
              <td>{score(row.metrics?.baseline)} → {score(row.metrics?.contextual)}</td>
              {showDistributionColumns && (row.distribution ? <>
                <td>{probability(row.distribution.top10_mass[0])} → {probability(row.distribution.top10_mass[1])}</td>
                <td>{signed(row.distribution.delta_entropy)} bit</td>
                <td>{row.distribution.js.toFixed(3)} bit</td>
                <td>{row.distribution.tv.toFixed(3)}</td>
                <td>{signed(row.distribution.information[1] - row.distribution.information[0])} bit</td>
              </> : <td colSpan={5}>暂无详细结果</td>)}
              <td><a href={`/samples/${row.id}`} aria-label={`查看样本 ${numberOf(row.id)} 对照`}>查看对照 <span aria-hidden="true">↗</span></a></td></tr>;
          })}
        </tbody></table></div>
      </section>
      {ranked && report.distribution_summary && <CorpusSummary data={report.distribution_summary}/>}
      <details className="method"><summary>查看实验方法与完整词表</summary>
        <div><p>两组使用同一份模型权重和解码配置。术语取自验证集标签，同一份词表用于全部样本。{ranked ? `全量指标覆盖 ${s.total} 条录音，逐 token 分布指标覆盖入选的 ${report.samples.length} 条。` : '结果覆盖本次抽取的录音。'}</p>
          <dl><dt>上下文</dt><dd>{report.context}</dd><dt>术语表</dt><dd>{terms.join('、')}</dd>
          <dt>模型与解码</dt><dd>{report.runtime.model} · {report.runtime.dtype} · vLLM {report.runtime.vllm} · 贪心解码 · {report.runtime.logprobs}</dd>
          <dt>数据</dt><dd>{report.dataset} · 验证集 · {report.revision}</dd></dl></div>
      </details>
    </>}
  </main>;
}

function HighlightsPage() {
  const {data: report, error} = useApi<Report>('/api/highlights');
  const s = report?.screening_summary;
  return <main className="workspace">
    <a className="back" href="/">← 返回实验总览</a>
    <Title title="全量筛选 · 重点案例" description="在整个验证集上做空上下文与共享术语表的配对转写，查看目标术语概率增幅最大的录音。"/>
    {!report || !s ? <Loading error={error}/> : <>
      <section className="metrics" aria-label="全量验证集指标">
        <div className="metric"><span>已完成验证集配对</span><strong>{s.complete} / {s.total}</strong><small>统一术语表 {report.terms.length} 项</small></div>
        <Metric label="目标术语命中" before={`${s.baseline.hits}/${s.targets}`} after={`${s.contextual.hits}/${s.targets}`} note={`${s.term_corrections} 条纠正 · ${s.term_regressions} 条退化`}/>
        <Metric label="字符错误率" before={pct(s.baseline.cer, 2)} after={pct(s.contextual.cer, 2)} note="按全量参考转写计算"/>
      </section>
      <section aria-labelledby="highlights-heading" className="distribution-section">
        <div className="section-heading"><div><h2 id="highlights-heading">{report.ranking_metric ? '术语概率增幅排名' : `入选的 ${report.samples.length} 条录音`}</h2>
          <p>术语概率为相同参考前缀下，完整目标术语 token 路径的联合概率。入选样本已补算整句 Top 10 和全词表分布。</p></div></div>
        <div className="table-scroll"><table className="score-table">
          <thead><tr>{report.ranking_metric && <th>排名</th>}<th>目标术语</th><th>术语概率</th><th>增幅</th><th>概率倍数</th><th>参考整句概率增益</th><th>详情</th></tr></thead>
          <tbody>{report.samples.map(row => {
            const score = row.screening;
            const multiplier = score?.term_gain_bits === undefined ? null : 2 ** score.term_gain_bits;
            return <tr key={row.id}>
              {report.ranking_metric && <td>{row.rank}</td>}
              <th scope="row">{row.target}</th><td>{score?.term_p ? `${probability(score.term_p[0])} → ${probability(score.term_p[1])}` : '—'}</td>
              <td>{gainLabel(score)}</td>
              <td>{multiplier === null ? '—' : `×${multiplier >= 1e4 ? multiplier.toExponential(2) : Number(multiplier.toPrecision(3)).toLocaleString('zh-CN')}`}</td>
              <td>{score ? `${signed(score.reference_gain_bits)} bit` : '—'}</td>
              <td><a href={`/samples/${row.id}`}>查看对照 ↗</a></td>
            </tr>;
          })}</tbody>
        </table></div>
        <p className="table-note">参考整句概率增益以 log₂ 概率差表示。词表统一取自验证集术语标签，所有录音收到相同词表。</p>
      </section>
    </>}
  </main>;
}

function CandidateComparison({pair}: {pair: Pair}) {
  const tokens = new Map<number, string>();
  for (const variant of [pair.baseline, pair.contextual]) {
    for (const token of variant.candidates) tokens.set(token.id, token.text);
  }
  return <div className="table-scroll"><table className="probability">
    <thead><tr><th scope="col">Token</th><th scope="col">空上下文</th><th scope="col">术语上下文</th></tr></thead>
    <tbody>{[...tokens].map(([id, text]) => <tr key={id}>
      <th scope="row"><span className="token">{text.trim() || `#${id}`}</span></th>
      {([pair.baseline, pair.contextual]).map((step, index) => {
        const candidate = step.candidates.find(token => token.id === id);
        return <td key={index}>{candidate ? <div className="bar-value">
          <span className={`bar-track condition-${index}`} aria-hidden="true"><i style={{width: pct(candidate.probability, 6)}}/></span>
          <span>{probabilityLabel(candidate.probability)} <small>第 {candidate.rank} 位</small></span>
        </div> : <span className="muted">未返回</span>}</td>;
      })}
    </tr>)}</tbody>
  </table></div>;
}

function Comparison({result}: {result: Result}) {
  const score = result.term_score;
  const pairs = score ? score.baseline.steps.map((baseline, i) => ({baseline, contextual: score.contextual.steps[i]})) : result.paired_steps;
  const [selected, setSelected] = useState<number | null>(null);
  const divergence = pairs.findIndex(pair => pair.baseline.selected !== pair.contextual.selected);
  const largestShift = pairs.reduce((best, candidate, index) => {
    const difference = (pair: Pair) => Math.abs(pair.contextual.logprob - pair.baseline.logprob);
    return difference(candidate) > difference(pairs[best]) ? index : best;
  }, 0);
  const position = selected ?? (score ? largestShift : divergence < 0 ? 0 : divergence);
  const pair = pairs[position];
  const evidence = <section aria-label="概率对照" className="evidence">
    <div className="section-heading"><div><h2>{score ? '目标术语概率' : '同前缀候选概率'}</h2>
      <p>{score ? '使用相同的参考转写前缀，比较目标术语对应 token 的原始概率。' :
        '显示两组生成路径分开前的共同位置，含首次分歧位置。'}</p></div></div>
    {score && <div className="term-strip">
      <span>「{score.baseline.term}」累计 log 概率</span>
      <strong>{score.baseline.logprob.toFixed(3)} → {score.contextual.logprob.toFixed(3)}</strong>
      <span>变化 {delta(score.contextual.logprob - score.baseline.logprob, 3)}</span>
      <small>参考前缀 {score.baseline.prefix ? `「${score.baseline.prefix}」` : '（起始位置）'}</small>
    </div>}
    {pair ? <>
      <label className="filter step-picker">Token 位置 <select value={position} onChange={event => setSelected(Number(event.target.value))}>
        {pairs.map((step, i) => <option key={i} value={i}>
          第 {i + 1} 步{!score && step.baseline.selected !== step.contextual.selected ? ' · 首次分歧' : ''}
        </option>)}
      </select></label>
      <CandidateComparison pair={pair}/>
      <p className="table-note">显示各组原始 Top 10 及所选 token。未返回表示该候选不在该组返回范围内。</p>
    </> : <p className="notice">当前转写没有可对照的 token。</p>}
  </section>;
  return <div className="comparison">
    <div className="transcripts">
      {(['baseline','contextual'] as const).map((condition, index) => <div key={condition} className={`transcript condition-${index}`}>
        <span className="eyebrow">{index === 0 ? '空上下文' : '术语上下文'}</span><p>{result[condition].text || '（空转写）'}</p>
      </div>)}
    </div>
    {result.detail ? <>
      <DetailedAnalysis data={result.detail}/>
      <GeneratedPaths paths={[result.baseline.steps, result.contextual.steps]}/>
      {score && <details className="method"><summary>查看目标术语的累计分数</summary>{evidence}</details>}
    </> : evidence}
  </div>;
}

function SamplePage({id}: {id: string}) {
  const {data: sample, error} = useApi<Sample>(`/api/samples/${id}`);
  return <main className="workspace">
    <a className="back" href={sample?.screening && !sample.rank ? '/highlights' : '/'}>{sample?.rank ? '← 返回概率增幅榜单' : sample?.screening ? '← 返回重点案例' : '← 返回实验总览'}</a>
    <Title title={`样本 ${numberOf(id)}${sample?.target ? ` · ${sample.target}` : ''}`} description={sample ? `预计算结果 · 录音 ${sample.duration.toFixed(1)} 秒 · ${sampleOutcome(sample)}` : '预计算结果'}/>
    {!sample ? <Loading error={error}/> : <>
      <div className="audio-line"><span>验证集录音</span><audio controls preload="metadata" src={`/api/samples/${id}/audio`} aria-label="播放验证集录音"/></div>
      <div className="transcript reference"><span className="eyebrow">参考转写</span><p>{sample.reference}</p></div>
      {sample.rank && sample.screening?.term_p && <p className="notice">术语概率增幅第 {sample.rank} 名 · {probability(sample.screening.term_p[0])} → {probability(sample.screening.term_p[1])} · {gainLabel(sample.screening)}</p>}
      {sample.result ? <Comparison result={sample.result}/> : <p role="alert" className="notice error">这条样本未完成推理。</p>}
    </>}
  </main>;
}

function LivePage() {
  const status = useApi<{live_configured: boolean; detailed_configured?: boolean}>('/api/status');
  const report = useApi<Report>('/api/report');
  const [domain, setDomain] = useState<string>();
  const [terms, setTerms] = useState<string>();
  const [source, setSource] = useState<File>();
  const [audioUrl, setAudioUrl] = useState('');
  const [recording, setRecording] = useState(false);
  const [permission, setPermission] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<Result>();
  const [job, setJob] = useState<{ status: string; stage: string; done: number; total: number; error?: string; result?: Result }>();
  const jobId = useRef<string | undefined>(undefined);
  const [canCancel, setCanCancel] = useState(false);
  const recorder = useRef<MediaRecorder | undefined>(undefined);
  const media = useRef<MediaStream | undefined>(undefined);
  const request = useRef<AbortController | undefined>(undefined);

  useEffect(() => {
    if (!source) { setAudioUrl(''); return; }
    const url = URL.createObjectURL(source);
    setAudioUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [source]);

  useEffect(() => {
    if (!recording) return;
    const start = Date.now();
    const timer = window.setInterval(() => {
      const seconds = Math.floor((Date.now() - start) / 1000);
      setElapsed(seconds);
      if (seconds >= 30 && recorder.current?.state === 'recording') recorder.current.stop();
    }, 200);
    return () => window.clearInterval(timer);
  }, [recording]);

  useEffect(() => {
    const release = () => {
      request.current?.abort();
      if (jobId.current) void fetch(`/api/compare/detailed/${jobId.current}`, {method: 'DELETE', keepalive: true}).catch(() => {});
      if (recorder.current) recorder.current.onstop = null;
      media.current?.getTracks().forEach(track => track.stop());
    };
    window.addEventListener('pagehide', release);
    return () => {
      window.removeEventListener('pagehide', release);
      release();
    };
  }, []);

  async function startRecording() {
    setError('');
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      setError('当前浏览器环境无法录音，请通过 HTTPS 或 localhost 打开，或使用上传音频。');
      return;
    }
    setPermission(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      media.current = stream;
      const capture = new MediaRecorder(stream);
      recorder.current = capture;
      const chunks: Blob[] = [];
      capture.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
      capture.onstop = () => {
        stream.getTracks().forEach(track => track.stop());
        media.current = undefined;
        setRecording(false);
        const ext = capture.mimeType.includes('mp4') ? 'm4a' : capture.mimeType.includes('ogg') ? 'ogg' : 'webm';
        if (chunks.length) setSource(new File(chunks, `现场录音.${ext}`, { type: capture.mimeType }));
        else setError('未收到有效录音，请重试。');
      };
      capture.onerror = () => {
        setError('录音中断，请检查麦克风后重试。');
        setRecording(false);
        stream.getTracks().forEach(track => track.stop());
      };
      capture.start();
      setResult(undefined);
      setElapsed(0);
      setRecording(true);
    } catch (err) {
      media.current?.getTracks().forEach(track => track.stop());
      setError(err instanceof DOMException && err.name === 'NotAllowedError'
        ? '麦克风权限未开启。可修改浏览器授权后重试，或上传音频。' : '无法打开麦克风，请检查录音设备。');
    } finally { setPermission(false); }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!source) return;
    const detailed = (event.nativeEvent as SubmitEvent).submitter?.getAttribute('value') === 'detailed';
    const form = new FormData(event.currentTarget);
    form.set('audio', source);
    setError('');
    setResult(undefined);
    setRunning(true);
    setJob(undefined);
    request.current = new AbortController();
    const {signal} = request.current;
    try {
      if (!detailed) {
        setResult(await api<Result>('/api/compare', {method: 'POST', body: form, signal}));
        return;
      }
      const {id} = await api<{id: string}>('/api/compare/detailed', {method: 'POST', body: form, signal});
      jobId.current = id;
      setCanCancel(true);
      while (!signal.aborted) {
        const status = await api<NonNullable<typeof job>>(`/api/compare/detailed/${id}`, {signal});
        setJob(status);
        if (status.status === 'complete') { setResult(status.result); return; }
        if (status.status === 'cancelled') return;
        if (status.status === 'failed') throw new Error(status.error || '详细分析失败');
        await new Promise(resolve => window.setTimeout(resolve, 700));
      }
    } catch (err) {
      if (err instanceof Error && err.name !== 'AbortError') setError(err.message);
    } finally {
      if (jobId.current) void fetch(`/api/compare/detailed/${jobId.current}`, {method: 'DELETE', keepalive: true}).catch(() => {});
      jobId.current = undefined;
      setCanCancel(false);
      setRunning(false);
    }
  }

  async function cancel() {
    if (!jobId.current) return;
    setCanCancel(false);
    try {
      await api(`/api/compare/detailed/${jobId.current}`, {method: 'DELETE'});
    } catch (err) {
      setCanCancel(true);
      if (err instanceof Error) setError(err.message);
    }
  }

  const disabled = running || recording || permission;
  const stages: Record<string, string> = {loading: '加载模型', quick: '生成基础转写', beam: '束搜索', score: '评分整句候选', tokens: '计算逐 token 分布'};
  return <main className="workspace">
    <Title title="现场对照" description="上传一段音频或录音，实时查看空上下文与术语上下文的区别。"/>
    {status.error && <p role="alert" className="notice error">无法读取现场推理状态。请刷新后重试。</p>}
    {status.data?.live_configured === false && <p role="status" className="notice">现场推理未配置。实验总览仍可查看。</p>}
    <form className="experiment" onSubmit={submit}>
      <section aria-labelledby="audio-heading">
        <h2 id="audio-heading">音频来源</h2>
        <div className="audio-actions">
          <label className="button upload" aria-disabled={disabled}>上传音频<input type="file" disabled={disabled} accept="audio/*,.m4a,.webm,.ogg" onChange={event => {
            const file = event.target.files?.[0];
            if (file) { setSource(file); setError(''); setResult(undefined); }
            event.target.value = '';
          }}/></label>
          <button type="button" disabled={running || permission} onClick={() => recording ? recorder.current?.stop() : void startRecording()}>
            {recording ? '停止录音' : permission ? '等待麦克风授权…' : '使用麦克风'}
          </button>
          {recording && <span className="recording" role="status"><i/>正在录音 <span aria-hidden="true">00:{String(elapsed).padStart(2,'0')}</span></span>}
        </div>
        {audioUrl && !recording ? <div className="audio-line"><span>{source?.name}</span><audio src={audioUrl} controls aria-label="试听现场音频"/></div> :
          <p className="table-note">支持 30 秒以内的音频。录音完成后可试听再提交。</p>}
      </section>
      <section aria-labelledby="context-heading"><h2 id="context-heading">术语上下文</h2>
        <label>领域背景<textarea name="domain" rows={2} maxLength={400} value={domain ?? report.data?.context ?? defaultDomain} onChange={e => setDomain(e.target.value)}/></label>
        <label>术语表<textarea name="glossary" rows={2} maxLength={1000} value={terms ?? report.data?.terms.join('、') ?? defaultTerms} onChange={e => setTerms(e.target.value)}/></label>
      </section>
      <div className="audio-actions"><button className="primary" disabled={!source || disabled || !status.data?.live_configured} type="submit">
        快速对照
      </button>
      {status.data?.detailed_configured && <button disabled={!source || disabled} type="submit" value="detailed">运行详细分析</button>}
      {canCancel && <button type="button" onClick={() => void cancel()}>取消详细分析</button>}
      </div>
      {(running || job?.status === 'cancelled') && <p role="status" className="table-note">
        {job?.status === 'cancelled' ? '详细分析已取消，可以重新运行。'
          : job?.status === 'cancelling' ? '正在取消详细分析…'
          : job ? `${stages[job.stage] || job.stage} ${job.done}/${job.total}` : '正在提交，首次运行需要加载模型。'}
      </p>}
      {error && <p role="alert" className="notice error">{error}</p>}
    </form>
    {result && <Comparison result={result}/>}
  </main>;
}

function App() {
  const path = window.location.pathname;
  const live = path === '/compare';
  const detail = /^\/samples\/(sample-\d{2,})$/.exec(path);
  return <><a className="skip-link" href="#page-content">跳到内容</a><Header live={live}/>
    <div id="page-content">{live ? <LivePage/> : detail ? <SamplePage id={detail[1]}/> : path === '/highlights' ? <HighlightsPage/> : <ReportPage/>}</div></>;
}

createRoot(document.getElementById('root')!).render(<App/>);
