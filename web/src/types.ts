export interface VisualTargetConditions {
  venues?: string[]
  surfaces?: string[]
  distance_min?: number | null
  distance_max?: number | null
  track_conditions?: string[]
  expected_pace?: string | null
  tags?: string[]
}

export interface VisualNoteDecay {
  active: boolean
  weight: number
  note_date?: string
  summary: string | null
  target_conditions?: VisualTargetConditions | null
}

export interface HorsePrediction {
  frame_num: number | null
  horse_num: number
  horse_id: string
  horse_name: string
  sex_age?: string
  weight_carried?: number | null
  jockey_name?: string
  trainer_name?: string
  horse_weight?: number | null
  weight_diff?: number | null
  l3_base_win_prob: number
  l3_base_place_prob: number
  l4_final_win_prob: number
  l4_final_place_prob: number
  win_odds: number
  win_ev: number
  running_style?: string
  early_speed_index?: number
  traffic_risk: number
  draw_bias?: number
  in_box5?: boolean
  upset_flag?: boolean
  upset_badges?: string[]
  upset_reasons?: string[]
  visual_note_decay?: VisualNoteDecay
}

export interface BetTicket {
  bet_type: string
  combination: string
  prob: number
  odds: number
  ev: number
  stake_yen: number
  is_quant_bet?: boolean
  is_upset_bet?: boolean
  source_strategies?: string[]
  role?: string
  upset_horse_num?: number
  upset_horse_name?: string
  badges?: string[]
  reason?: string
}

export interface CoursePaceHistory {
  venue_code?: string
  venue_name?: string
  surface?: string
  distance?: number | null
  track_condition?: string | null
  sample_races: number
  pattern_code: 'HIGH_PACE_ATTRITION' | 'SLOW_PACE_FRONT' | 'BALANCED' | string
  pattern_label: string
  front_top3_rate: number
  closer_top3_rate: number
  upset_closer_rate: number
  attrition_index: number
  summary_text: string
}

export interface UpsetCandidate {
  horse_num: number
  horse_id: string
  horse_name: string
  win_odds: number
  popularity?: number | null
  running_style?: string
  l4_final_win_prob: number
  l4_final_place_prob: number
  badges: string[]
  reasons: string[]
  summary: string
}

export interface WideNagashi3Bet {
  type: string
  label?: string
  action: 'BUY' | 'SKIP'
  axis_horse_num: number | null
  axis_horse_name?: string
  partner_horse_nums: number[]
  partner_horse_names?: string[]
  points: number
  unit_yen: number
  cost_yen: number
  torigami_guarded?: boolean
  expected_value: number
  hit_prob: number
  ev_threshold?: number
  skip_reason?: string | null
  tickets?: BetTicket[]
}

export interface SanrenpukuForm12Bet {
  type: string
  label?: string
  action: 'BUY' | 'SKIP'
  col1: number[]
  col2: number[]
  col3: number[]
  col1_names?: string[]
  col2_names?: string[]
  col3_names?: string[]
  points: number
  unit_yen: number
  cost_yen: number
  expected_value: number
  hit_prob: number
  ev_threshold?: number
  skip_reason?: string | null
  tickets?: BetTicket[]
}

export interface RacePrediction {
  race_id: string
  race_date: string
  race_no: number
  race_num: number
  venue: string
  venue_code: string
  race_name: string
  start_time: string
  surface: string
  distance: number | null
  grade_class: string
  track_condition: string | null
  field_size: number
  is_win5_leg: boolean
  rank: 'S' | 'A' | 'B' | 'C'
  confidence: number
  action: 'BUY' | 'SKIP'
  main_action?: 'BUY' | 'SKIP'
  odds_status?: 'AVAILABLE' | 'PARTIAL' | 'PENDING_ODDS' | 'LOCKED_POST_RACE' | string
  is_locked_after_post?: boolean
  locked_reason?: string | null
  race_odds_updated_at?: string | null
  skip_reason: string | null
  box_numbers: number[]
  wide_nagashi3_bet?: WideNagashi3Bet
  baseline_bet: {
    type: string
    action?: 'BUY' | 'SKIP'
    cost_yen: number
    expected_value: number
    hit_prob: number
    ev_threshold?: number
    skip_reason?: string | null
    tickets?: BetTicket[]
  }
  sanrenpuku_form12_bet?: SanrenpukuForm12Bet
  optimal_bets: BetTicket[]
  simulation_summary: {
    n_trials: number
    n_nige?: number
    n_senko?: number
    pace_mean_index?: number
    expected_pace: string
    pace_distribution: {
      SLOW: number
      MIDDLE: number
      HIGH: number
    }
  }
  course_pace_history?: CoursePaceHistory
  upset_candidates?: UpsetCandidate[]
  upset_bets?: BetTicket[]
  prob_source?: string
  prob_source_label?: string
  horses: HorsePrediction[]
}

export interface PredictionsDocument {
  schema_version: string
  prediction_mode: string
  is_production_prediction: boolean
  warning?: string
  race_date: string
  available_dates: string[]
  generated_at: string
  odds_updated_at: string
  ev_policy?: Record<string, number | string>
  races: RacePrediction[]
}

export interface Win5Candidate {
  horse_num: number;
  frame_num: number | null;
  horse_name: string;
  jockey_name?: string;
  l4_final_win_prob: number;
  l3_base_win_prob?: number;
  win_odds: number;
  win_ev: number;
  running_style?: string;
}

export interface Win5MissingLeg {
  race_id: string;
  race_date?: string;
  race_no?: number;
  venue?: string;
  race_name?: string;
  surface?: string;
  reason?: string;
}

export interface Win5Leg {
  leg_index: number;
  race_id: string;
  race_date: string;
  race_no: number;
  venue: string;
  race_name: string;
  start_time: string;
  surface?: string;
  distance?: number | null;
  prob_source?: string;
  prob_source_label?: string;
  is_obstacle_fallback?: boolean;
  candidates: Win5Candidate[];
}

export interface Win5Preset {
  label: string;
  short_label?: string;
  max_points?: number;
  budget_yen: number;
  points: number;
  counts_per_leg?: number[];
  selections: number[][];
  est_hit_prob: number;
}

export interface Win5Document {
  schema_version: string;
  prediction_mode: string;
  is_production_prediction: boolean;
  warning?: string;
  target_date: string;
  race_date: string;
  generated_at: string;
  is_complete_win5: boolean;
  status?: string;
  incomplete_reason?: string | null;
  missing_legs?: Win5MissingLeg[];
  default_preset?: string;
  preset_order?: string[];
  legs: Win5Leg[];
  presets: Record<string, Win5Preset>;
}

export interface StrategyResult {
  strategy: string;
  ev_threshold: number;
  total_races: number;
  buy_races: number;
  skip_races: number;
  buy_rate: number;
  hit_races: number;
  hit_rate: number;
  total_stake_yen: number;
  total_return_yen: number;
  net_profit_yen: number;
  roi_pct: number;
  max_drawdown_yen: number;
  max_drawdown_pct: number;
  max_losing_streak: number;
  avg_expected_ev: number;
  equity_curve: Array<{
    date: string;
    stake_yen: number;
    return_yen: number;
    buy_races: number;
    hit_races: number;
    cum_profit_yen: number;
    drawdown_yen: number;
  }>;
}

export interface ReliabilityBin {
  bin_index: number;
  count: number;
  pred_mean: number;
  actual_rate: number;
  abs_gap: number;
}

export interface ProbMetricSet {
  n_samples: number;
  n_races: number;
  log_loss: number;
  brier_score: number;
  ece: number;
  roc_auc: number;
  reliability_bins: ReliabilityBin[];
}

export interface ShapRow {
  feature: string;
  mean_abs_shap: number;
  share_pct: number;
  direction_corr: number;
}

export interface DualMainStrategyMeta {
  strategy: string
  ev_threshold: number
  label: string
  unit_yen: number
  points: number
  stake_per_race_yen: number
}

export interface BacktestReport {
  schema_version: string;
  model_version?: string;
  walk_forward_summary: {
    granularity?: "monthly" | "daily";
    test_start_month: string;
    test_start_date?: string | null;
    n_folds: number;
    full_date_range?: [string, string];
    total_db_races?: number;
    oos_date_range: [string, string]
    oos_races: number
    oos_rows: number
    n_trials?: number
    min_runners?: number
    odds_coverage: Record<string, number>
    l4_extension_policy?: Record<string, unknown>
    primary_strategies?: DualMainStrategyMeta[]
    dual_main_strategies?:
      | DualMainStrategyMeta[]
      | Record<
          string,
          {
            label: string
            buy_races: number
            hit_races: number
            hit_rate: number
            total_stake_yen: number
            total_return_yen: number
            net_profit_yen: number
            roi_pct: number
            max_drawdown_yen: number
            max_losing_streak: number
          }
        >
  }
  folds: Array<{
    fold: number;
    test_month: string;
    test_period?: string;
    test_date?: string;
    train_races: number;
    test_races: number;
    win_log_loss: number;
    win_brier: number;
    win_ece: number;
    win_auc: number;
    place_log_loss: number;
    place_ece: number;
  }>;
  probability_evaluation: Record<string, { win: ProbMetricSet; place?: ProbMetricSet }>;
  baseline_comparison: Record<string, StrategyResult>;
  strategy_matrix: StrategyResult[];
  mark_accuracy?: MarkAccuracySummary[];
  mark_daily_records?: MarkDailyRecord[];
  feature_audit: {
    passed: boolean;
    n_rows: number;
    n_features_evaluated: number;
    vif_scores: Record<string, number>;
    vif_warnings: Array<{ feature: string; vif: number }>;
    vif_errors: Array<{ feature: string; vif: number }>;
    high_correlation_pairs: Array<{ feature_a: string; feature_b: string; pearson_r: number }>;
    cross_layer_correlations: Array<{ l1_l2_feature: string; l4_variable: string; pearson_r: number }>;
  };
  shap_importance: {
    win: ShapRow[];
    place: ShapRow[];
  };
}

export interface MarkSpec {
  key: 'honmei' | 'taikou' | 'tanana' | 'renshita1' | 'renshita2' | 'ana' | string;
  symbol: string;
  label: string;
  className?: string;
}

export interface MarkDailyRecord {
  date: string;
  mark: string;
  symbol: string;
  label: string;
  races: number;
  win_hits: number;
  place_hits: number;
  tansho_return_yen: number;
  fukusho_return_yen: number;
  source?: string;
  archive_file?: string;
  model_version?: string;
}

export interface MarkAccuracySummary {
  key: string;
  symbol: string;
  label: string;
  races: number;
  win_hits: number;
  place_hits: number;
  win_rate: number;
  place_rate: number;
  tansho_return_yen: number;
  fukusho_return_yen: number;
  tansho_roi_pct: number;
  fukusho_roi_pct: number;
}

export interface PerformanceCategorySpec {
  key: string;
  label: string;
  group: string;
  description: string;
}

export interface PerformanceDailyRecord {
  date: string;
  category: string;
  buy_races: number;
  hit_races: number;
  stake_yen: number;
  return_yen: number;
  refund_yen?: number;
  status?: string;
  source?: string;
  archive_file?: string;
  settled_race_ids?: string[];
  model_version?: string;
}

export interface PerformanceHistoryDocument {
  schema_version: string;
  model_version?: string;
  generated_at: string;
  date_range: string[];
  categories: PerformanceCategorySpec[];
  daily_records: PerformanceDailyRecord[];
  mark_specs?: MarkSpec[];
  mark_daily_records?: MarkDailyRecord[];
}

export interface RaceResultPayoutItem {
  combination: string;
  payout_yen: number;
  popularity?: number | null;
}

export interface RaceResultTop3Entry {
  finish_pos: number;
  horse_num: number;
  frame_num?: number | null;
  horse_name: string;
  popularity?: number | null;
  win_odds?: number | null;
  finish_time_sec?: number | null;
  margin?: string | null;
  last_3f?: number | null;
}

export interface RaceBetSettlementItem {
  status: 'HIT' | 'MISS' | 'REFUND' | 'SKIP';
  action: 'BUY' | 'SKIP';
  stake_yen: number;
  return_yen: number;
  refund_yen: number;
  profit_yen: number;
  tickets_count: number;
  hit_combos: string[];
}

export interface RaceResultEntry {
  race_id: string;
  race_date: string;
  venue_name?: string;
  race_num?: number | null;
  race_name?: string;
  is_finished: boolean;
  race_status: 'FINISHED' | 'CANCELED' | string;
  top3: RaceResultTop3Entry[];
  scratched_horse_nums: number[];
  payouts: {
    tansho: RaceResultPayoutItem[];
    fukusho: RaceResultPayoutItem[];
    wide: RaceResultPayoutItem[];
    sanrenpuku: RaceResultPayoutItem[];
  };
  settlement: {
    wide_nagashi3: RaceBetSettlementItem;
    sanrenpuku_box5: RaceBetSettlementItem;
    sanrenpuku_form12: RaceBetSettlementItem;
    quant_wide: RaceBetSettlementItem;
  };
}

export interface RaceResultsDocument {
  schema_version: string;
  model_version?: string;
  generated_at: string;
  total_races: number;
  available_dates: string[];
  results: Record<string, RaceResultEntry>;
}
