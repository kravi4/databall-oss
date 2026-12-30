# 02 · Reconstructable basketball objects

## Identity and containment

    league > season > competition > game > period > clock interval
                                         |           |
                                   possession ---- control ---- phase
                                         |           |
                                   opportunity ---- action ---- subaction
                                     |       |         |
                                 decision   option    outcome
    franchise > team spell > roster > stint > lineup > player role
    media > segment > frame > observation > assignment > tactical episode

A game is identified by provider plus padded string ID, then mapped to one canonical contest. A stint is maximal under fixed membership and may split a possession. A possession groups a team's scoring opportunity including eligible rebounds. A control is a provider interval or reconstructed unit with its own boundary convention. Keep raw source row, counted flag, scored outcomes, evidence quality, parent possession and any alternative links. Never merge provider controls on clock alone.

An opportunity exists before its realization. A passing window that closes without a pass must appear in the denominator. A recorded action is a discrete source event. An inferred screen is an interval hypothesis with participants. A primary actor can be a shooter while upstream contributors are linked by many edges. Outcome describes points and consequences. State value describes conditional future return. A shot location describes coordinates. Quality requires an expectation conditional on an explicitly limited feature set.

A player has a stable ID and many effective-dated affiliations. Role is the distribution of assigned opportunities, skill is conditional performance, and archetype is an estimated grouping with versioned inputs. A matchup is exposure, an assignment is latent responsibility, coverage is a coordinated response, and a scheme is a distribution over responses to comparable cues. Neither a rotation nor a fitted scheme reveals intent. Injuries are reports or episodes, availability is an eligibility assessment, contracts are obligation schedules, transactions are packages of dated legs, and hypothetical rosters occupy isolated scenario namespaces.

## Dynamic multigraph

$$ G_t=(V_t,E_t,X_t,R_t),\quad P(E_{1:T}\mid O_{1:T})\propto P(E_1)\prod_t P(O_t\mid E_t)\prod_{t>1}P(E_t\mid E_{t-1}). $$

V contains entities, X contains coordinates and state, E contains directed edges and R assigns relation types. O is observed evidence. This factorization assumes Markov dynamics conditional on included context. A screen has a screener, beneficiary and defender. Store one event and a role bridge instead of three independent successes. Keep joint assignment paths, mutually exclusive hypotheses and null states. Two correlated signals from a shared feed count as one lineage branch. For a .6 switch and .4 stay path worth 1.3 and .9 points, the mean is 1.14. Path variance alone is .0384 square points. Add within-path variance by total variance.

Persist entity, source_revision, identity_bridge, control, action, opportunity, participant, segment, observation, relation, candidate_history, claim and witness. Each revision carries effective and known intervals. The action-control bridge stores all candidates, probability, rule and disposition. Only a mutually exclusive verified attribution enters a hard count. Store Parquet facts by season and game bucket, transactional keys and approvals in SQL, and graph views by interval overlap. Query a stint by half-open time plus stable order at ties. Test orientation flips, player permutations, overlapping roster spells, repeated IDs, appended future revisions and duplicate provider rows. Any cardinality change without an explicit bridge stops publication.
