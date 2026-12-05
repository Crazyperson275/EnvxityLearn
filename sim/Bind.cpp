// The _sim python module. The bindings themselves are in bind/
#include "bind/Common.h"

NB_MODULE(_sim, m) {
	// Registration order matters: a class has to be registered before anything deriving from it
	BindUtils(m);
	BindEnvSet(m);
	BindGae(m);
	BindComponents(m);
}
