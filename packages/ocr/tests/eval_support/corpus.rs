//! Original prose for the OCR evaluation (written for these tests, public domain).
//!
//! Deliberately varied: proper nouns, dialogue with curly quotes, numbers and dates,
//! ordinals, Roman numerals, hyphenated compounds, em-dashes, semicolons, abbreviations,
//! rare words, all-caps words. These are the tokens a garble detector must not flag.

pub const CORPUS: &[&str] = &[
    "The letter from Mrs. Halloran arrived on the 14th of March, 1847, and Tobias Ferrand \
     read it twice before he understood what she wanted. She asked him to come to Kestrel \
     Bay at once; the old surveyor had died, and nobody else in the parish could read the \
     maps he had left behind.",
    "\u{201c}You will go, of course,\u{201d} said his brother Edmund, folding the paper into \
     quarters. \u{201c}It is three days by coach, and the roads are terrible in spring. Take \
     the grey mare and leave before Thursday.\u{201d}",
    "Tobias did not answer at first. He was thinking of the chart that hung above the \
     surveyor\u{2019}s desk, a long strip of vellum marked in brown ink with soundings, \
     sandbanks and the names of wrecks: the Marguerite, the Lady Constance, the Albatross. \
     He had seen it once, as a boy of nine or ten, and had never forgotten it.",
    "Chapter XII of the parish history describes the harbour as it stood in 1790, with \
     forty-two fishing boats, a customs house and a lighthouse that burned whale oil until \
     the keeper complained of the smoke. The author, a Reverend Josiah Pettigrew, admits \
     that half his figures were guesses; the other half, he says, were worse.",
    "By the time the coach reached Ashcombe the rain had turned to sleet. Tobias shared \
     the inside seats with a wool merchant from Leeds, a silent clergyman and a girl of \
     perhaps seventeen who read a French novel without once looking up. At the inn they \
     were given mutton, boiled potatoes and a jug of thin beer, and charged 3s. 6d. for \
     the privilege.",
    "\u{201c}Is it far to the Bay?\u{201d} he asked the landlord.",
    "\u{201c}Twenty miles, or thereabouts. Twenty-five if the ford is up.\u{201d} The \
     landlord wiped his hands on his apron. \u{201c}You\u{2019}ll be the new surveyor, \
     then. They say old Quill left everything in a muddle\u{2014}papers in the oven, maps \
     in the bread bin. I wouldn\u{2019}t know myself.\u{201d}",
    "Mrs. Halloran met him at the gate of the survey house. She was a small, brisk woman \
     with ink on her fingers and a pencil behind one ear, and she led him straight past \
     the parlour to a back room where the shutters had been closed for a month. Dust lay \
     on every surface. In the corner stood a brass theodolite, its lenses clouded, its \
     tripod bound with string.",
    "\u{201c}He measured everything,\u{201d} she said. \u{201c}The depth of the channel, \
     the height of the tide, the width of the church door. He said a place that is not \
     measured is a place that cannot be defended. I never knew what he meant by that, and \
     I don\u{2019}t suppose I ever shall.\u{201d}",
    "The papers filled eleven crates. Some were dated, most were not; some were written \
     in a careful copperplate, others in a hurried scrawl that ran off the edge of the \
     page. Tobias sorted them by the light of two candles, laying out the charts on the \
     floor and weighting their corners with books: a Bible, an almanac for 1839, the third \
     volume of Gibbon and a treatise on the cultivation of turnips.",
    "On the fourth night he found the notebook. It was bound in green cloth, no larger \
     than his hand, and every page was covered with columns of numbers. At the top of the \
     first page, in capitals, Quill had written a single word: SOUNDINGS. Beneath it, \
     smaller, a date\u{2014}the 2nd of November\u{2014}and the initials J. Q.",
    "The numbers made no sense to him at first. They rose and fell without pattern, \
     sixty-one, fifty-eight, seventy, twelve, and then, abruptly, a long run of zeroes. \
     He copied them onto a fresh sheet and laid it beside the great chart, and slowly, as \
     the candle burned down, he began to see the shape of something under the water that \
     no map had ever shown.",
    "In the morning he walked down to the quay. The fishermen were mending nets on the \
     cobbles, and the tide was out, so that the harbour was a wide, shining plain of mud \
     dotted with gulls and stranded boats. An old man sat on an upturned crate, smoking a \
     clay pipe and watching the horizon with the patient attention of someone who expects \
     nothing from it.",
    "\u{201c}Did you know Mr. Quill?\u{201d} Tobias asked him.",
    "\u{201c}Knew him forty years.\u{201d} The old man took the pipe from his mouth. \
     \u{201c}Strange fellow. Always out in that little boat of his, dropping a line over \
     the side, writing in his book. Said the bottom of the bay was moving. Moving! As if \
     the sea floor could get up and walk away like a dog.\u{201d}",
    "Tobias thanked him and went back up the hill. That afternoon he wrote to his brother: \
     \u{201c}I believe Quill was right, though I cannot yet prove it. The channel has \
     shifted at least two hundred yards to the north since 1820, and it is still moving. \
     If the harbour silts up, the town will die within a generation.\u{201d}",
    "Edmund\u{2019}s reply came nine days later, brief and practical, as all his letters \
     were. He advised caution, patience and a second opinion; he enclosed a banker\u{2019}s \
     draft for twenty pounds and a list of instruments that might be bought in Plymouth. \
     At the bottom, almost as an afterthought, he had added: Mother asks whether you are \
     eating properly. I told her you are not.",
    "So the spring passed. Tobias rowed out each morning with Quill\u{2019}s notebook in \
     his coat, took his own soundings at the same marks and compared the figures by \
     lamplight. By May he had filled a notebook of his own. By June he was certain, and \
     by the end of July the harbour master, the vicar and two of the larger ship-owners \
     were certain too, though they did not like it.",
    "Appendix IV lists the soundings taken between 1821 and 1848, with the depth in \
     fathoms at each of the twenty-six marks. The figures for mark XIX are missing for \
     the years 1830 to 1834, when, according to a note in the margin, the buoy was \
     carried away in a storm and not replaced.",
];
