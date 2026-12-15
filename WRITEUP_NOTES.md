# Notes for the write-up

## Downsides of each modelling route (to demonstrate with evidence)

In the write-up we will show, with evidence from our results, the general strengths and weaknesses of the three  
modelling routes: process-based (01, reflex equation), data-driven (02, CNN) and hybrid (03, neural operator).  
These lists are the general downsides of each route, not our results. For each one we will look for a result that  
shows it, or explain why our setup does not test it.

### Process-based (01, reflex equation)

1. It is only as good as the equation. Accuracy is limited by how well the written-down physics matches reality, and  
   parts of the system the equation leaves out show up as bias.
2. It has a domain of validity. It is reliable only where its assumptions hold; outside that domain it still gives an  
   answer, with no warning.
3. Its uncertainty assumes the model is correct. Error bars from the fit cover noise, not model-form error, so they  
   are too narrow exactly when the model is wrong.
4. It needs data that excites the physics. If the input that drives the relationship is missing (for the reflex, no  
   head movement), the parameters cannot be identified.
5. It needs domain knowledge for each new problem. A different sensor pair needs a different equation.
6. It ignores everything outside the model, even patterns in the data that carry useful information.
7. Richer models get harder to identify. Terms added to reduce model error (time constants, nonlinearity,  
   time-varying parameters) add parameters the same data may not pin down.
8. Its uncertainty depends on an assumed noise model. If the noise is not what the likelihood assumes (correlated,  
   heavy-tailed), the intervals are miscalibrated.

### Data-driven (02, CNN)

1. It needs training examples with known answers. Its accuracy is limited by how well those examples represent the  
   cases it will meet.
2. It interpolates, but does not reliably extrapolate. Outside the range of its training data it can give confident,  
   wrong answers.
3. Its uncertainty is learned from the training data. Outside that data its error bars can be too narrow, and an  
   ensemble reduces this only partly.
4. The training data sets hidden priors. For example, the range of delays it was trained on becomes an assumption  
   about the answer.
5. It is hard to see what it uses. It can rely on shortcuts or artefacts in the data that do not hold elsewhere.
6. Results depend on design and training choices (architecture, learning rate, number of epochs), which need tuning  
   and separate validation data.
7. It needs many examples and many people. Variation between people means it must see enough of them to generalize.
8. Nothing forces its answers to be physically consistent.

### Hybrid (03, neural operator)

1. It inherits the fixed structure of the physics part. Errors in that structure (for example, one constant delay per  
   window) are not fixed by the learning.
2. It inherits the data needs and training cost of the learned part.
3. The learned part learns whatever the training data contains, including behaviour that has nothing to do with the  
   physics it was meant to replace.
4. Its uncertainty comes from two sources (the fit and the learned part), and how to combine them is a modelling  
   choice. A poor combination gives miscalibrated intervals.
5. It has more design decisions: what to learn, what to keep fixed, and how the two connect.
6. It is harder to diagnose. An error can come from either part, so finding the cause needs tests that switch each part  
   off.
7. It can cost more to run. Our delay search evaluates the learned operator once for every candidate delay.
8. It is only partly interpretable: the search step is physical, but the learned response is not.
