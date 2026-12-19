/* ==========================================================================
   Single Student Risk Predictor Controller (/predict)
   - Explicit Run assessment scoring with AbortController + request ID guard
   - Starts idle; marks existing result out of date when inputs change
   - Linear pass-probability scale showing 50% & 75% tier thresholds
   - Diverging TreeSHAP feature driver list built safely with textContent
   ========================================================================== */

(function (window, document) {
  'use strict';

  function init() {
    const form = document.getElementById('predictionForm');
    if (!form) return;

    const tracker = window.LearnLift.createRequestTracker();
    const predictBtn = document.getElementById('predictBtn');
    const resultCard = document.getElementById('resultCard');

    const adviseBtnCheck = () => {
      const valid = typeof form.checkValidity === 'function' ? form.checkValidity() : true;
      const requiredFields = Array.from(form.querySelectorAll('[required]'));
      const filled = requiredFields.every(field => String(field.value || '').trim() !== '');
      predictBtn.disabled = !(valid && filled);
    };
    const retryBtn = document.getElementById('retryPredictBtn');
    const staleBanner = document.getElementById('predStaleBanner');
    const errorMsgEl = document.getElementById('predictErrorMsg');
    const predScoreEl = document.getElementById('predScore');
    const predPassHero = document.getElementById('predPassHero');
    const predRiskEl = document.getElementById('predRisk');
    const predFailProbEl = document.getElementById('predFailProb');
    const riskThumb = document.getElementById('predRiskThumb');
    const explainSec = document.getElementById('shapExplainSection');
    const explainList = document.getElementById('shapDriversList');
    const adviceEl = document.getElementById('predAdviceText');
    let hasScoredOnce = false;

    function clearStaleState() {
      resultCard.classList.remove('is-stale');
      if (staleBanner) staleBanner.hidden = true;
    }

    function markStaleIfScored() {
      if (!hasScoredOnce) return;
      if (resultCard.getAttribute('data-state') === 'success') {
        resultCard.classList.add('is-stale');
        if (staleBanner) staleBanner.hidden = false;
      }
    }

    async function runPrediction() {
      adviseBtnCheck();
      if (predictBtn.disabled) return;
      const req = tracker.next();
      clearStaleState();
      window.LearnLift.clearErrorBanner('resultCard');
      window.LearnLift.setPanelState(resultCard, 'loading');
      window.LearnLift.setButtonLoading(predictBtn, true);

      const fd = new FormData(form);
      const payload = {
        code_module: fd.get('code_module'),
        highest_education: fd.get('highest_education'),
        imd_band: fd.get('imd_band'),
        age_band: fd.get('age_band'),
        gender: fd.get('gender'),
        disability: fd.get('disability'),
        studied_credits: fd.get('studied_credits'),
        num_of_prev_attempts: fd.get('num_of_prev_attempts'),
        assessments_submitted: fd.get('assessments_submitted'),
        registration_lead_time: fd.get('registration_lead_time')
      };

      try {
        const data = await window.LearnLift.apiPost('/api/predict', payload, { signal: req.signal });
        if (!tracker.isLatest(req.id)) return;

        predScoreEl.textContent = data.predicted_grade_formatted;
        predPassHero.textContent = data.pass_probability + '%';
        predFailProbEl.textContent = data.dropout_risk_probability + '%';
        adviceEl.textContent = data.recommended_action;

        const passPct = Math.max(0, Math.min(100, Number(data.pass_probability || 0)));
        riskThumb.style.left = passPct.toFixed(1) + '%';

        predRiskEl.textContent = '';
        predRiskEl.className = 'll-risk-chip ' + data.tier_class;
        const iconName = data.tier_class === 'success' ? 'check-circle' : (data.tier_class === 'warning' ? 'alert-triangle' : 'alert-circle');
        predRiskEl.appendChild(window.LearnLift.createIconSvg(iconName, 14));
        const tierSpan = document.createElement('span');
        tierSpan.textContent = window.LearnLift.mapRiskDisplayLabel(data.tier_class, data.risk_level);
        predRiskEl.appendChild(tierSpan);

        explainList.textContent = '';
        if (data.explanations && data.explanations.length > 0) {
          const maxAbs = Math.max(...data.explanations.map(e => Math.abs(e.impact)), 0.01);
          data.explanations.forEach(item => {
            const row = document.createElement('div');
            row.className = 'll-shap-row';

            const nameEl = document.createElement('span');
            nameEl.textContent = item.feature;

            const track = document.createElement('div');
            track.className = 'll-shap-mid';
            const center = document.createElement('div');
            center.className = 'll-shap-center';
            const bar = document.createElement('div');
            bar.className = 'll-shap-bar ' + (item.direction === 'positive' ? 'pos' : 'neg');
            const halfPct = Math.min(50, Math.round((Math.abs(item.impact) / maxAbs) * 50));
            bar.style.width = halfPct + '%';
            track.appendChild(center);
            track.appendChild(bar);

            const valEl = document.createElement('strong');
            valEl.className = (item.direction === 'positive' ? 'text-success' : 'text-danger') + ' ll-tabular-nums';
            valEl.textContent = (item.impact >= 0 ? '+' : '') + Number(item.impact).toFixed(2);

            row.appendChild(nameEl);
            row.appendChild(track);
            row.appendChild(valEl);
            explainList.appendChild(row);
          });
          explainSec.hidden = false;
        } else {
          explainSec.hidden = true;
        }
        hasScoredOnce = true;
        clearStaleState();
        window.LearnLift.setPanelState(resultCard, 'success');
      } catch (err) {
        if (err && err.name === 'AbortError') return;
        if (!tracker.isLatest(req.id)) return;
        clearStaleState();
        if (errorMsgEl) errorMsgEl.textContent = (err && err.message) || 'Prediction request failed.';
        window.LearnLift.setPanelState(resultCard, 'error');
      } finally {
        if (tracker.isLatest(req.id)) {
          window.LearnLift.setButtonLoading(predictBtn, false);
          adviseBtnCheck();
        }
      }
    }

    if (retryBtn) retryBtn.addEventListener('click', runPrediction);

    form.addEventListener('submit', event => {
      event.preventDefault();
      runPrediction();
    });

    form.querySelectorAll('input, select').forEach(el => {
      el.addEventListener('input', () => {
        adviseBtnCheck();
        markStaleIfScored();
      });
      el.addEventListener('change', () => {
        adviseBtnCheck();
        markStaleIfScored();
      });
    });

    adviseBtnCheck();
    window.LearnLift.setPanelState(resultCard, 'idle');
  }

  document.addEventListener('DOMContentLoaded', init);
})(window, document);
