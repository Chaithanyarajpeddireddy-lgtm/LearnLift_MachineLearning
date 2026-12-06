/* ==========================================================================
   Hyperparameter Tuning Playground Controller (/playground)
   - Trains ONLY on explicit "Run model" / "Run validation curve" click
   - Single data-state panels (#tuneResultCard & #tuneSweepCard)
   - Separate AbortController trackers + stale estimator guards + Retry
   ========================================================================== */

(function (window, document) {
  'use strict';

  function init() {
    const root = document.getElementById('playgroundRoot');
    if (!root) return;

    const moduleFilter = window.LEARNLIFT_MODULE || 'ALL';
    const algSelect = document.getElementById('algorithmSelect');
    const runBtn = document.getElementById('trainBtn');
    const sweepBtn = document.getElementById('sweepBtn');
    const tuneRetryBtn = document.getElementById('tuneRetryBtn');
    const sweepRetryBtn = document.getElementById('sweepRetryBtn');

    const resultCard = document.getElementById('tuneResultCard');
    const sweepCard = document.getElementById('tuneSweepCard');
    const tuneLoadingName = document.getElementById('tuneLoadingName');
    const tuneLoadingElapsed = document.getElementById('tuneLoadingElapsed');
    const sweepLoadingElapsed = document.getElementById('sweepLoadingElapsed');
    const tuneErrorMsg = document.getElementById('tuneErrorMsg');
    const sweepErrorMsg = document.getElementById('sweepErrorMsg');

    const tuneTracker = window.LearnLift.createRequestTracker();
    const sweepTracker = window.LearnLift.createRequestTracker();
    let tuneTimer = null;
    let sweepTimer = null;

    function stopTimer(kind) {
      if (kind === 'tune' && tuneTimer) {
        window.clearInterval(tuneTimer);
        tuneTimer = null;
      } else if (kind === 'sweep' && sweepTimer) {
        window.clearInterval(sweepTimer);
        sweepTimer = null;
      }
    }

    function startTimer(kind, el) {
      stopTimer(kind);
      const startTs = Date.now();
      if (el) el.textContent = '0 s';
      const id = window.setInterval(() => {
        const secs = Math.max(0, Math.floor((Date.now() - startTs) / 1000));
        if (el) el.textContent = secs + ' s';
      }, 1000);
      if (kind === 'tune') tuneTimer = id;
      else sweepTimer = id;
    }

    const sliderBindings = [
      ['dt_depth', 'val_dt_depth'],
      ['rf_est', 'val_rf_est'],
      ['rf_depth', 'val_rf_depth'],
      ['gb_est', 'val_gb_est'],
      ['gb_lr', 'val_gb_lr'],
      ['knn_k', 'val_knn_k'],
      ['lr_c', 'val_lr_c']
    ];

    sliderBindings.forEach(pair => {
      const input = document.getElementById(pair[0]);
      const out = document.getElementById(pair[1]);
      if (input && out) {
        input.addEventListener('input', () => { out.textContent = input.value; });
      }
    });

    function showAlgGroup(alg) {
      ['dt', 'rf', 'gb', 'knn', 'lr'].forEach(g => {
        const el = document.getElementById('params_' + g);
        if (el) el.hidden = g !== alg;
      });
    }

    algSelect.addEventListener('change', () => {
      showAlgGroup(algSelect.value);
      tuneTracker.abort();
      sweepTracker.abort();
      stopTimer('tune');
      stopTimer('sweep');
      window.LearnLift.setButtonLoading(runBtn, false);
      window.LearnLift.setButtonLoading(sweepBtn, false);
      window.LearnLift.setPanelState(resultCard, 'idle');
      window.LearnLift.setPanelState(sweepCard, 'idle');
    });

    async function runTuning() {
      const req = tuneTracker.next();
      const capturedAlg = algSelect.value;
      const optLabel = algSelect.options[algSelect.selectedIndex];
      if (tuneLoadingName) tuneLoadingName.textContent = optLabel ? optLabel.text : capturedAlg;

      window.LearnLift.clearErrorBanner('tuneResultCard');
      window.LearnLift.setPanelState(resultCard, 'loading');
      window.LearnLift.setButtonLoading(runBtn, true);
      startTimer('tune', tuneLoadingElapsed);

      const payload = {
        algorithm: capturedAlg,
        module: moduleFilter,
        max_depth: capturedAlg === 'dt' ? document.getElementById('dt_depth').value : document.getElementById('rf_depth').value,
        criterion: document.getElementById('dt_criterion').value,
        n_estimators: capturedAlg === 'rf' ? document.getElementById('rf_est').value : document.getElementById('gb_est').value,
        learning_rate: document.getElementById('gb_lr').value,
        n_neighbors: document.getElementById('knn_k').value,
        c_val: document.getElementById('lr_c').value
      };

      try {
        const data = await window.LearnLift.apiPost('/api/tune', payload, { signal: req.signal });
        if (!tuneTracker.isLatest(req.id) || capturedAlg !== algSelect.value) return;

        document.getElementById('metricTrainAcc').textContent = data.train_acc + '%';
        document.getElementById('metricTestAcc').textContent = data.test_acc + '%';
        document.getElementById('metricGap').textContent = (data.gap >= 0 ? '+' : '') + data.gap + '%';
        document.getElementById('metricFitTime').textContent = window.LearnLift.formatFitTime(data.fit_time_ms);

        if (data.train_samples != null) {
          document.getElementById('metricTrainSub').textContent = Number(data.train_samples).toLocaleString() + ' training rows';
        }
        if (data.test_samples != null) {
          document.getElementById('metricTestSub').textContent = Number(data.test_samples).toLocaleString() + ' holdout rows';
        }

        const tn = Number(data.confusion_matrix.tn || 0);
        const fp = Number(data.confusion_matrix.fp || 0);
        const fn = Number(data.confusion_matrix.fn || 0);
        const tp = Number(data.confusion_matrix.tp || 0);
        document.getElementById('cm_tn').textContent = tn.toLocaleString();
        document.getElementById('cm_fp').textContent = fp.toLocaleString();
        document.getElementById('cm_fn').textContent = fn.toLocaleString();
        document.getElementById('cm_tp').textContent = tp.toLocaleString();

        const diagBanner = document.getElementById('diagBanner');
        const diagIcon = document.getElementById('diagIcon');
        const diagTitle = document.getElementById('diagTitle');
        const diagText = document.getElementById('diagText');

        diagBanner.className = 'diagnosis-banner ' + data.diag_class;
        diagIcon.textContent = '';
        if (data.diag_class === 'danger') {
          diagIcon.appendChild(window.LearnLift.createIconSvg('alert-circle', 18));
          diagTitle.textContent = 'Overfitting detected';
        } else if (data.diag_class === 'warning') {
          diagIcon.appendChild(window.LearnLift.createIconSvg('alert-triangle', 18));
          diagTitle.textContent = 'Underfitting detected';
        } else {
          diagIcon.appendChild(window.LearnLift.createIconSvg('check-circle', 18));
          diagTitle.textContent = 'Optimal generalization';
        }
        diagText.textContent = data.diagnosis;
        window.LearnLift.setPanelState(resultCard, 'success');
      } catch (err) {
        if (err && err.name === 'AbortError') return;
        if (!tuneTracker.isLatest(req.id) || capturedAlg !== algSelect.value) return;
        if (tuneErrorMsg) tuneErrorMsg.textContent = (err && err.message) || 'Tuning request failed.';
        window.LearnLift.setPanelState(resultCard, 'error');
      } finally {
        if (tuneTracker.isLatest(req.id)) {
          stopTimer('tune');
          window.LearnLift.setButtonLoading(runBtn, false);
        }
      }
    }

    async function runSweep() {
      const req = sweepTracker.next();
      const capturedAlg = algSelect.value;

      window.LearnLift.clearErrorBanner('tuneSweepCard');
      window.LearnLift.setPanelState(sweepCard, 'loading');
      window.LearnLift.setButtonLoading(sweepBtn, true);
      startTimer('sweep', sweepLoadingElapsed);

      const payload = {
        algorithm: capturedAlg,
        module: moduleFilter,
        criterion: document.getElementById('dt_criterion').value,
        n_estimators: document.getElementById('rf_est').value,
        learning_rate: document.getElementById('gb_lr').value
      };

      try {
        const sweep = await window.LearnLift.apiPost('/api/tune-sweep', payload, { signal: req.signal });
        if (!sweepTracker.isLatest(req.id) || capturedAlg !== algSelect.value) return;

        window.LearnLift.setPanelState(sweepCard, 'success');
        if (window.LearnLiftCharts) {
          window.LearnLiftCharts.renderValidationCurveChart('tuneSweepChart', sweep);
        }
      } catch (err) {
        if (err && err.name === 'AbortError') return;
        if (!sweepTracker.isLatest(req.id) || capturedAlg !== algSelect.value) return;
        if (sweepErrorMsg) sweepErrorMsg.textContent = (err && err.message) || 'Parameter sweep failed.';
        window.LearnLift.setPanelState(sweepCard, 'error');
      } finally {
        if (sweepTracker.isLatest(req.id)) {
          stopTimer('sweep');
          window.LearnLift.setButtonLoading(sweepBtn, false);
        }
      }
    }

    runBtn.addEventListener('click', runTuning);
    if (sweepBtn) sweepBtn.addEventListener('click', runSweep);
    if (tuneRetryBtn) tuneRetryBtn.addEventListener('click', runTuning);
    if (sweepRetryBtn) sweepRetryBtn.addEventListener('click', runSweep);

    showAlgGroup(algSelect.value);
    window.LearnLift.setPanelState(resultCard, 'idle');
    window.LearnLift.setPanelState(sweepCard, 'idle');
  }

  document.addEventListener('DOMContentLoaded', init);
})(window, document);
