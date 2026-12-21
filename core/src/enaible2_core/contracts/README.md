# contracts

These shared types define box and mask geometry, class probabilities, bills of
materials and model inputs. The package depends only on `pydantic` and `numpy`.

The central type is `ClassifiedInstance`: an instance from the detector with the class
posterior of the classifier. The bag stage needs nothing else.

Serialization preserves values across round trips. Constructors validate posteriors
and reject degenerate geometry.

Collections are tuples because the models are frozen. `Crop` is a dataclass because it
holds a tensor and never crosses a process boundary. `probs` is a tuple of floats, since a
NumPy field would make `==` raise and break the round-trip guarantee.
