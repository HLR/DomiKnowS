import {decide} from "../../decision.cjs";
self.onmessage = event => self.postMessage(decide(event.data));
