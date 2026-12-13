# How beliefs and preferences shape legal move choices {#sec:active-inference}

## From declared categorical factors to the posterior belief at a decision

The game engine defines which information reaches a seat. The agent then
encodes that projection as observations of a partially observable Markov
decision process. Its model distinguishes a hidden state $s_t$, observed
modalities $o_t^m$, and a control $u_t$. A policy $\pi$ specifies a
sequence of controls over a finite horizon. Following the discrete-state
construction of @dacosta2020discrete, the model uses a likelihood $A$,
controlled transitions $B$, an initial state distribution $D$, and a
policy prior $E$. For a factorized model, the likelihood of an observation
depends on a declared subset $\mathcal A_m$ of hidden factors, and each
successor factor depends on a subset $\mathcal B_f$ of the preceding state.
The play and learning experiments execute these calculations in
Cardference's NumPy backend. The backend receives bound arrays and the
encoded observation from the agent [@sec:gnn-binding].

| Symbol | Meaning |
|:---|:---|
| $h$, $s(h)$, $q_i(h)$ | Game history, engine state, and seat $i$'s permitted record |
| $p_t$, $q_t$ | A model's predicted state distribution and its posterior after evidence |
| $A$, $B$ | Observation likelihood and controlled transition |
| $C$, $D$, $E$ | Log preferences, initial state prior, and policy prior |
| $\mathcal L_i(h)$, $u$, $\pi$ | Legal engine moves, a modeled control, and a control sequence |
| $S(\pi)$, $Q(\pi)$ | Predicted policy score and the resulting distribution over policies |

Table: Notation at the game and inference boundaries. The seat record
$q_i(h)$ describes information delivered by the rules. The posterior
$q_t$ assigns probabilities to the agent's declared hidden states.
{#tbl:cardference-notation}

$$
\begin{aligned}
P(s_{0:T},o_{0:T},\pi)
  ={}& E(\pi)D(s_0)
       \prod_{t=0}^{T}\prod_m A_m(o_t^m\mid s_t^{\mathcal A_m})\\
     &{}\times\prod_{t=0}^{T-1}\prod_f
       B_f(s_{t+1}^f\mid s_t^{\mathcal B_f},u_t^f(\pi)).
\end{aligned}
$$ {#eq:aif-model}

In the single-factor categorical case of [@eq:aif-model], the empirical
prior and the posterior follow Bayes' rule. The initial prior is $D$,
and later priors use the action actually taken at the previous decision.
Write $B_u(s',s)=P(s'\mid s,u)$.

$$
p_t(s) = \sum_r B_{u_{t-1}}(s,r)\,q_{t-1}(r),
$$ {#eq:aif-prediction}

$$
q_t(s) = \frac{A(o_t\mid s)p_t(s)}
                 {\sum_r A(o_t\mid r)p_t(r)}.
$$ {#eq:aif-filter}

The empirical prior in [@eq:aif-prediction] can be reused until another
observation arrives. The single-factor agent refuses an observation
whose evidence in [@eq:aif-filter] is zero. For positive evidence, the
same update minimizes the variational free energy of a candidate belief
$q$. Here $p(s,o)$ is the state–observation model for the current
decision, with the empirical prior supplying its state distribution
[@dacosta2020discrete; @smith2022tutorial].

$$
F(q;o)=\mathbb E_q[\log q(S)-\log p(S,o)]
      =D_{\mathrm{KL}}(q\Vert p(\cdot\mid o))-\log p(o).
$$ {#eq:aif-vfe}

The second equality in [@eq:aif-vfe] follows from Bayes' rule. The
minimum over unrestricted beliefs occurs at the posterior because the
divergence vanishes there. When a joint table is too large to carry from
decision to decision, the runtime stores one distribution per factor.
The NumPy renderer uses a finite sequence of simultaneous mean-field
updates beginning at uniform marginals [@wainwright2008variational]. Each
factor update uses the previous sweep's marginals for its neighbors. If
$\ell_m$ denotes the log evidence of the encoded observation for
modality $m$ and $p_f^\epsilon=\max(p_f,\epsilon)$ denotes the floored
factor prior, the update is

$$
q_f^{\mathrm{new}}(s_f)\propto
  p_f^\epsilon(s_f)\exp\left(
      \sum_{m:\,f\in\mathcal A_m}
         \mathbb E_{\prod_{j\in\mathcal A_m\setminus\{f\}}q_j}
             [\ell_m(s^{\mathcal A_m})]\right).
$$ {#eq:aif-mean-field}

For a one-hot vector $w_m$, only the observed category contributes. A
supplied soft evidence vector uses the same expression with its entries
as log weights. In both cases, $\epsilon$ is the machine epsilon of the
renderer’s double-precision type.

$$
\ell_m(s^{\mathcal A_m})=\sum_o w_m(o)
  \log\!\left[\max\{A_m(o\mid s^{\mathcal A_m}),\epsilon\}\right].
$$ {#eq:aif-soft-evidence}

Equal weights give a log geometric mean of the floored likelihood
column. This can vary with the hidden state, so a uniform vector can
still affect inference. The update also assigns finite log weight to a
zero model probability. A categorical statement about the exact support
of a model prior therefore describes the prior before the numerical floor.
The filter uses the declared dependencies in $A$ and $B$ while approximating
posterior correlations through products of marginals. A finite sequence of
simultaneous sweeps carries no general convergence guarantee.
[@fig:inference-atlas] locates this belief update within a decision cycle.

The approximation enters at two stages. With one parent per likelihood
modality and a product prior, the observation update factorizes for the
supplied prior. Prediction from a previous joint belief can still couple
successor factors through shared uncertain parents, even if their
transitions are conditionally independent given those parents. Carrying
only the predicted marginals discards that dependence. Agreement with a
joint enumeration from the supplied product prior measures the current
update under that prior [@wainwright2008variational].

## Base priors, conditioned initialization, and exact marginal checks

The static $D$ arrays hold base factor marginals. At a first decision the
renderer uses an explicit prior if one is supplied. Otherwise it uses
the model's observation-conditioned initializer where available and $D$
elsewhere. At a later decision the agent supplies an empirical prior
propagated from the previous belief and executed control. For factor $f$,
the contraction generalizes [@eq:aif-prediction] by taking the expectation
of $B_f(s'_f\mid s^{\mathcal B_f},u_f)$ under the product of the previous
parent marginals. The same likelihood update then applies to the new
observation.

Kuhn provides a concrete distinction. Each base card marginal is uniform
over jack, queen, and king. When the focal player sees a queen, the
initializer puts all focal-rank mass on the queen and assigns equal
opponent-rank mass to jack and king. It also initializes the betting
node. The opponent exclusion comes from the initializer's dealing rule,
because the model's focal-rank readout by itself does not condition the
opponent card. In the blackjack abstraction, the initializer likewise
sets the observed hand and dealer upcard, together with the modeled
initial phase and unresolved dealer state. This is information the seat
can use before the first transition, even though the base priors describe
the model before a specific hand is observed.

::: {.definition #def:aif-exact-marginal title="Enumerated inference target"}
For a fixed observation encoding and selected prior, define the joint
reference $P_\epsilon$ over assignments of all modeled factors by
normalizing the following weight over the finite state space.

$$
P_\epsilon(s\mid w)\propto
\exp\!\left(\sum_f\log p_f^\epsilon(s_f)
     +\sum_m\ell_m(s^{\mathcal A_m})\right).
$$ {#eq:aif-enumerated-target}

Its exact marginal for factor $f$ sums the normalized weights in
[@eq:aif-enumerated-target] over assignments with the given value of $s_f$.
:::

The inference audit runs the same GNN strategy used for interactive
play. It opens every declared decision game at each supported seat
count and rotates the focal seat across fixed deal keys. The focal
agent plays its selected actions. Peers use the first-legal baseline
except in Kuhn, where a last-legal peer can bet after a pass to expose
a return decision. Each trajectory ends at settlement or the audited decision
limit. The receipt records cases that settle before the focal seat
can act. Consecutive focal decisions can have intervening draws or
peer moves. A modeled transition summarizes that interval.

The reference uses categorical evidence for the context cue and the
recorded weights for the unobserved consequence modality. The first
decision starts from the model's initializer. At later decisions, an
independent contraction of the previous runtime marginals through
$B$, using the control actually executed, supplies the predicted prior.
This reference compares against the prior that the production agent
passed to its filter. Both paths then use the same float floor and
seat-projected evidence. The exact reference enumerates the full joint
space of the declared factors in [@def:aif-exact-marginal].

For factor $f$ of decision $d$, let $p_{df}^*$ denote the reference
marginal and $q_{df}$ the renderer marginal. The audit uses the largest
factor-level total variation distance at that decision.

$$
\Delta_d=\max_f\frac12\sum_v\bigl|q_{df}(v)-p_{df}^*(v)\bigr|.
$$ {#eq:aif-audit-tv}

The record covers {{AUDIT_PROJECTED_DECISIONS}} decisions across
{{AUDIT_GAMES}} decision games and {{AUDIT_CONFIGURATIONS}} seat
configurations. Of these, {{AUDIT_LATER_DECISIONS}} use a propagated
prior. The largest value of [@eq:aif-audit-tv] is
{{AUDIT_MAX_MARGINAL_TV}} and the largest discrepancy in an input
prior is {{AUDIT_MAX_PRIOR_ERROR}} at the recorded precision. The
finite reference shares the declared categories and conditioning
inputs. These comparisons establish arithmetic agreement for the
fixed trajectories. Calibration against physical hidden state or
performance against other policies requires a separate experiment.

![Arithmetic checks on fixed focal decisions. The bars count initial and later decisions in each game. The reference computes the propagated prior from the previous runtime belief and its executed control, then enumerates the declared joint posterior. Independent calculations of the policy scores and probabilities both use the current runtime posterior. The table reports the largest posterior total variation across factors and largest absolute differences in the filter prior, policy score, and policy probability at the receipt's recorded precision. These are fixed-case discrepancies.](../../output/figures/model_inference_audit.png){#fig:model-inference-audit}

![Forecast updates on the first fixed trajectory with a later focal decision in each named game. Lines give runtime posterior percentages by declared forecast category. Hollow markers give the independently enumerated marginals at the same decisions. Tick labels identify the initializer or show the preceding move class and cue used to propagate the previous runtime belief through the transition tensor. These are conditional paths on the recorded deals.](../../output/figures/model_belief_trajectories.png){#fig:model-belief-trajectories}

The coverage summary in [@fig:model-inference-audit] and the
example paths in [@fig:model-belief-trajectories] come from
`src/gnn_cards/validation/golden/model_inference_audit.json`. The
receipt records the model and rule digests, game, seat count, phase,
concrete move, and reference and runtime marginals for each case.

## How preferences and information gain contribute to policy scores

Under a given policy, let $q(s)$ be the predictive state distribution for
a future step and let $q_m(o)=\sum_s q(s)A_m(o\mid s^{\mathcal A_m})$.
Preferences enter through $C_m(o)$, a vector of log preference scores.
Its normalized counterpart is $P_{C_m}(o)\propto\exp C_m(o)$. For a single
modality and predictive step, write $H$ for Shannon entropy and define
$I_q(S;O_m)$ using the joint $q(s)A_m(o\mid s^{\mathcal A_m})$.

$$
G_m =
 D_{\mathrm{KL}}\!\left(q_m\,\middle\|\,P_{C_m}\right)
   + \mathbb E_q[H(A_m(\,\cdot\mid S^{\mathcal A_m}))],
$$ {#eq:aif-efe}

$$
-G_m = \mathbb E_{q_m}[C_m(O_m)] + I_q(S;O_m)
         - \log \sum_o \exp C_m(o).
$$ {#eq:aif-negative-efe}

Expanding the KL divergence gives
$-H(q_m)-\mathbb E_{q_m}[C_m]+\log\sum_o\exp C_m(o)$.
Combining the two entropies yields the information term in
[@eq:aif-negative-efe]. The renderer accumulates expected utility
and state information gain over the modeled steps and modalities.
Under the conditional independence of observations given the state in
[@eq:aif-model], the gap between summed marginal and joint information gain
is $\sum_m H(O_m)-H(O_{1:M})$. This follows by cancelling the conditional
entropies in the two expressions. A predictive distribution with redundant
cues can therefore give a larger sum than the joint information gain.
For a fixed horizon, modality set and preference vectors, the renderer
omits the same log normalizer for every policy. Its score $S(\pi)$ equals
the sum of negative expected free energies plus
$\sum_{t,m}\log\sum_o \exp C_m(o)$. The offset cancels in pairwise
differences and in the normalized policy posterior. It can change the
sign of an individual score. Comparing policies with different horizons
or different sets of modalities requires an explicit check of the offsets.

$$
Q(\pi) \propto E(\pi)\exp\{\gamma S(\pi)\},
\qquad
S(\pi)=\sum_{t,m}
  \left(\mathbb E_{q_{tm}^\pi}[C_m(O_m)] + I_{q_t^\pi}(S;O_m)\right).
$$ {#eq:aif-policy-posterior}

In code, the NumPy renderer's `infer_states` implements the belief
update in [@eq:aif-mean-field]. Its `step_terms` contracts the transitions
and likelihoods and evaluates both terms in [@eq:aif-policy-posterior].
The agent ranks the controls associated with enabled engine moves and
stores the selected control for the next belief update.

The information term has the same expected entropy-reduction form as
Bayesian measures of the information supplied by an experiment. Its target
in the play profiles is the declared latent state under the
action-conditioned forecast. Active inference models can also attach value
to novelty, the expected reduction in uncertainty about model parameters.
Here the adaptive profiles use the current categorical posterior means of
the learned likelihoods and transitions in the same state-information score
as the fixed profiles. An opponent-modeling study could define a
forecast over card allocations or the parameters of an opponent's strategy,
with the information terms specified for those variables
[@lindley1956information; @friston2015epistemic; @schwartenbeck2019exploration;
@southey2005bayes].

The observation update minimizes variational free energy for the present
evidence. The action score uses a separate predictive objective that
explicitly values information about the represented hidden state.
An exact reward-maximizing POMDP can also value an informative action
through its effect on later decisions. In the one-step play profiles, the
information term can affect the action even when there is no subsequent
decision in the modeled horizon [@kaelbling1998planning; @millidge2021whence].

The implemented softmax evaluates the log prior with a numerical floor.
The policy portion of the audit starts from the renderer's factor
marginals, holds the policy table fixed, and independently contracts
$B$ and $A$ through each control sequence. It computes conditional
entropy and expected utility from the resulting distributions, then
independently applies the softmax in [@eq:aif-policy-posterior]. The
comparison uses an absolute tolerance of {{AUDIT_POLICY_TOLERANCE}}
for signed policy scores, posterior probabilities, and normalization.
This tests the policy calculation with the same starting belief. The
audit also verifies the policy table order, checks that every enabled
concrete move maps to a modeled control, and confirms the selected
move has the highest posterior rank among its eligible candidates.
Moves that share a semantic class and evidence category may receive
the same score. Their ties follow the stable order of engine actions.
The approximation from state inference is measured separately by
[@eq:aif-audit-tv].

The precision $\gamma$ controls the influence of the entire score relative
to the policy prior. The preference scale $\beta$ has a different role.
When the outcome modality encodes a reward $r(o)$, setting
$C(o)=\beta r(o)$ rescales its utility while leaving the information term
fixed.

::: {.proposition #prop:aif-preference-limit title="Large preference scale"}
For a fixed finite policy set, fixed horizon, and strictly positive fixed
policy priors, assume the reward preference is the only term scaled by
$\beta$. If $\gamma>0$, the policy posterior in
[@eq:aif-policy-posterior] concentrates on the maximizers of modeled
expected cumulative reward as $\beta\to+\infty$.
:::

**Proof.** Write $S_\beta(\pi)=\beta \mu(\pi)+K(\pi)$, where $\mu$ is the modeled
expected cumulative reward and $K$ contains all fixed terms. For a
maximizer $\pi^\star$ and a policy with $\mu(\pi)<\mu(\pi^\star)$,

$$
\log\frac{Q_\beta(\pi)}{Q_\beta(\pi^\star)}
= \log\frac{E(\pi)}{E(\pi^\star)}
  +\gamma\bigl(K(\pi)-K(\pi^\star)\bigr)
  -\gamma\beta\bigl(\mu(\pi^\star)-\mu(\pi)\bigr).
$$ {#eq:aif-preference-limit}

The log ratio in [@eq:aif-preference-limit] tends to minus infinity for
each nonmaximizing policy. Their total mass tends to zero because the
policy set is finite.

The limit in [@prop:aif-preference-limit] concerns the reward, beliefs,
opponent model, and horizon represented in the model. An approximate shoe,
a restricted action set, or an insufficient horizon changes that maximization
problem. At a finite
preference scale, the information term can change a choice. A renderer
ablation that disables information gain retains expected log preference
as its objective. The separate single-factor `epistemic=False`
ablation drops only conditional ambiguity from [@eq:aif-efe], leaving
the risk term and its predictive entropy. These variants implement distinct
objectives and are identified separately in comparisons.

## The executable Kuhn forecast from a private rank to a legal move

The graphical abstract [@fig:inference-atlas] shows the route from
observation to choice. The executable arrays are given in
[@fig:kuhn-model-reference]. At the first decision,
the seat's private rank supplies the
observed context category. For a queen, the row $A_0(\mathrm{Queen},:)$ has
its largest entry under the balanced outlook. The initial outlook prior
$D_0$ is uniform, so Bayes' rule gives the normalized queen row itself.
The consequence modality supplies neutral evidence and the initial
consequence prior $D_1$ puts its mass on small or no change. At that
decision the game permits pass or bet. Both moves use their neutral
cue for a queen. For a king, pass uses its neutral cue and bet uses its
favorable cue.

::: {.example #ex:kuhn-opening-forecast title="Audited queen and king openings"}
[]{#kuhn-worked-opening}For rank $r$, write $q_0^r$ for the opening posterior over adverse,
balanced, and favorable outlooks. Normalizing the likelihood rows under
the common uniform prior gives

$$
q_0^{Q}=\left(\tfrac18,\tfrac34,\tfrac18\right)^\top,
\qquad q_0^{K}=\left(\tfrac18,\tfrac18,\tfrac34\right)^\top.
$$ {#eq:kuhn-opening-rank-posterior}

For a legal move with encoded control $u$, the projected consequence
probabilities are the matrix–vector product

$$
\widehat q_1^{\,u,r}=B_1(:,:,u)\,q_0^r .
$$ {#eq:aif-kuhn-play-forecast}

The identity likelihood $A_1$ reads out this forecast. The expected
consequence preference is $C_1^\top\widehat q_1^{\,u}$ and the state
information gain for this modality is the entropy of
$\widehat q_1^{\,u,r}$ because its observation is deterministic given
the forecast state. The outlook contribution is shared by the two
moves and the policy priors are equal. Writing $u_b(r)$ and $u_p(r)$
for the bet and pass controls, the bet-minus-pass score is

$$
\begin{aligned}
\Delta S(r)={}& C_1^\top \bigl(\widehat q_1^{\,u_b(r),r}
                         -\widehat q_1^{\,u_p(r),r}\bigr)\\
 &+ H\bigl(\widehat q_1^{\,u_b(r),r}\bigr)
   -H\bigl(\widehat q_1^{\,u_p(r),r}\bigr).
\end{aligned}
$$ {#eq:kuhn-opening-score-contrast}

For the queen, bet predicts slightly greater consequence entropy.
Pass has the larger expected log preference, and the combined score
favors pass. For the king, the favorable-cue bet has a larger expected
log preference than the neutral-cue pass and the combined score
favors bet. Both choices agree with the recorded audit
[@fig:inference-atlas].
:::

The rows of $B_1$ here describe model categories for losing chips,
small or no change, and gaining chips. They are predictive outputs of
the declaration. Realized payoffs come from the betting sequence and
the game's settlement rule [@sec:gnn-binding; @sec:classical-results].

## How an opponent's bet changes the reference belief {#what-a-bet-reveals-under-an-explicit-opponent-model}

Suppose the focal player holds a queen. The remaining two ranks, jack
and king, are initially equiprobable for the opponent because the deal is
without replacement. After the focal player checks, let $\rho_J$ and
$\rho_K$ be the opponent's probabilities of betting with each rank.
If the opponent bets and $\rho_J+\rho_K>0$, applying
[@eq:aif-filter] to this action evidence yields

$$
P(J\mid Q,\mathrm{bet})=\frac{\rho_J}{\rho_J+\rho_K},
\qquad
P(K\mid Q,\mathrm{bet})=\frac{\rho_K}{\rho_J+\rho_K}.
$$ {#eq:aif-kuhn-posterior}

With a call paying $+w$ against a jack and $-w$ against a king for $w>0$, and a
fold paying $-f$ for the lost ante, a risk-neutral decision compares
$w\{P(J\mid Q,\mathrm{bet})-P(K\mid Q,\mathrm{bet})\}$ with $-f$.
A call has strictly higher expected reward when the jack posterior exceeds
$(w-f)/(2w)$. In Kuhn's standard payoffs, $w$ is twice the ante $f$.
Against the canonical second-seat equilibrium strategy, the opponent
bets after a check with $\rho_J=1/3$ and $\rho_K=1$. The jack posterior
is then $1/4$, exactly the threshold at which the queen is indifferent
between calling and folding. The inference depends on the opponent's
strategy as well as the card-removal constraint. For a different
opponent, the same public action can imply a different decision
[@kuhn1950poker; @southey2005bayes].

The packaged analytical probe implements the initial exclusion of the
observed rank. Its public-node transition uses card-marginal opponent
probabilities and its betting nodes restrict the focal actions. The
card-sensitive update in [@eq:aif-kuhn-posterior] is a reference
calculation for a richer state model with a rank-specific action
likelihood. The [executable opening](#kuhn-worked-opening)
uses the ordinal outlook distribution and the legal-move forecast.
The analytical threshold applies to a subsequent decision facing a
bet, with an opponent strategy and payoff rule stated explicitly.

## Where legal masks, planning horizons, and parameter learning enter

The GNN agent ranks fixed-horizon policies and chooses the first whose
initial control decodes to an enabled game action. The chosen control
and policy index are recorded together so that the next belief uses the
same transition as the move returned to the engine. Its batched interface
processes decisions sequentially through the same belief, respecting the
row masks. The single-factor agent instead scores only the enabled action
indices. It minimizes the cost in deterministic mode or samples
proportionally to $\exp(-\gamma\,\mathrm{cost})$ when configured for
stochastic choice with positive finite precision. Prior weights are constant
across the enabled actions. Its vectorized, one-step interface
starts independent rows from $D$ and is available for fixed action axes
without learning.

Above a one-step horizon, the single-factor planner can minimize the sum
of successive costs along an open-loop sequence, propagating the predicted
belief between steps. The observation-branching variant takes its next
decision inside the expectation over observations, following the
sophisticated-inference construction of @friston2021sophisticated. If
$\Phi(q,u,o)$ denotes the Bayes update after predicting with $u$,
and $\mathcal L_t$ is the enabled action set at the real decision, the
implemented recursion has the form

$$
V_h(q)=\min_{u\in\mathcal L_t}
 \left\{g(q,u)+\sum_o q_u(o)V_{h-1}\bigl(\Phi(q,u,o)\bigr)\right\},
\qquad V_0=0.
$$ {#eq:aif-recursion}

In [@eq:aif-recursion], $g$ is the single-step cost of the chosen ablation.
The recursion reuses the real decision's action subset at hypothetical nodes. It does
not call the game engine to recompute future legal actions or simulate
an opponent outside the transition model. Search is exhaustive up to a
declared node cap and refuses an over-budget tree.

Optional online learning initializes Dirichlet concentration arrays from
the supplied likelihood and transition columns scaled by a prior strength.
The likelihood update adds $q_t(s)$ to the row for the observed category.
The transition update uses a filtered two-state posterior,

$$
\xi_{t-1,t}(s,s')\propto
 q_{t-1}(s)B(s'\mid s,u_{t-1})A(o_t\mid s'),
\qquad
\Delta b_{s',s,u_{t-1}}=\xi_{t-1,t}(s,s').
$$ {#eq:aif-dirichlet}

The transition update in [@eq:aif-dirichlet] uses the likelihood before
the current observation changes the counts. Columns are normalized to
their posterior means before scoring the next action. These are
belief-weighted counts from observations and executed actions, with no
backward smoothing over later observations or hidden card labels from the
engine. Episode reset restores the belief prior and retains learned counts.
Learning comparisons therefore depend on exposure order and episode
boundaries as well as the model.

## Learning likelihoods and transitions in the factorized GNN play models

The fixed and learning agents use the same GNN declaration, observation
encoder, control map, and NumPy inference. The learning modes enable
updates to likelihood A, transition B, or both. Each uses Dirichlet
concentrations initialized from the declared categorical columns scaled
by the default prior mass per column. The support stays fixed. Preferences, base priors, and the policy prior stay
at their declared values [@dacosta2020discrete; @smith2022tutorial].

::: {.definition #def:gnn-factor-learning title="Expected categorical counts on the declared support"}
For a likelihood column with conditioning assignment $\mathbf s_{\mathcal P_m}$,
an observed category $o_{t,m}$ contributes

$$
\Delta a_m(o,\mathbf s_{\mathcal P_m})=
\mathbf 1[o=o_{t,m}]\prod_{j\in\mathcal P_m}q_{t,j}(s_j).
$$ {#eq:gnn-a-count}

For transition factor $f$, let $\widehat q_{t,f}$ be its predicted marginal
under the committed control $u_{t-1,f}$. The local filtered pair weight is

$$
\widehat\xi_f(s'_f,\mathbf s_{\mathcal P_f})\propto
B_f(s'_f,\mathbf s_{\mathcal P_f},u_{t-1,f})
\prod_{j\in\mathcal P_f}q_{t-1,j}(s_j)
\frac{q_{t,f}(s'_f)}{\widehat q_{t,f}(s'_f)}.
$$ {#eq:gnn-b-count}

Terms with zero predicted successor probability contribute zero. The agent
restricts updates to the declared support and uses the normalized posterior
mean of the concentration column as the learned model array.
:::

The pair construction uses filtered factor marginals as a local
approximation to the joint trajectory posterior. It rescales the one-step
prediction to match the next filtered belief on supported successor states,
then normalizes the pair table. The update shares the use of expected
counts with online expectation maximization for hidden Markov models.
Cappé's method uses a recursive smoothing calculation for complete-data
sufficient statistics. The GNN learner uses adjacent filtered beliefs and
Dirichlet concentrations for its declared factorization
[@cappe2011onlineem].

Between consecutive focal decisions, the pair weight in [@eq:gnn-b-count] is
applied to the latent-outlook factor. The predicted-consequence factor is
counted only at settlement. At a decision, the
context encoder supplies the observed likelihood category. The forecast
modality remains unobserved at that point. At settlement the agent bins
its own payoff as an ordinal consequence and uses it to update the
transition of the last committed action. This supplies transition
evidence even when the episode ends after one decision. It is a proxy
for the last forecast, since earlier moves and peers contribute to the
settlement. Hidden card labels never enter the update. The deterministic
consequence likelihood stays fixed. The learner accumulates counts from
committed decisions and applies them at settlement, so the parameter arrays
stay constant within each deal. Concentrations carry forward across
completed training deals.
Frozen evaluation imports the learned means and updates beliefs while
holding those means fixed.

For an enabled column with $k$ supported categories, $k$ stored
probability cells represent $k-1$ independent normalized degrees of
freedom. Singleton columns and structural zeros are fixed. The inventory
separates stored fixed cells, learnable support cells, and independent
degrees of freedom. These counts describe fit capacity even when a
training run does not visit every control and conditioning assignment.
The inventory counts the deployed model arrays. Training concentrations,
posterior beliefs, and runtime caches are recorded separately where
they are needed to reproduce inference or resume training.

The fitted state serializes to a versioned checkpoint bound to the game,
the digest of the source GNN document, and the fitted families. Loading a
checkpoint verifies the declared support, concentrations no smaller than
the prior, and agreement between each stored estimate and its
concentration mean. An imported checkpoint is frozen unless adaptation is
requested explicitly, and an abandoned episode contributes no counts.
